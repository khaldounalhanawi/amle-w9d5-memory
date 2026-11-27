import json
import operator
from pathlib import Path
from typing import Annotated, Optional, TypedDict

from langgraph.types import StreamWriter, interrupt

from .core import classify_query, formulate_query, stream_reply, triage
from .knowledge import (
	LOW_CONFIDENCE,
	MAX_RETRIEVAL_ATTEMPTS,
	KnowledgeBase,
	fastembed_embedder,
	format_passages,
)
from .notify import Ledger, send_reply
from .policy import approval_for_state, is_authorised
from .schema import QueryRoute
from .tools import look_up_customer

CORPUS_DIR = Path(__file__).resolve().parent.parent.parent / "knowledge_base"


def _no_writer(_event) -> None:
	pass


class TicketState(TypedDict):
	ticket_id: str
	ticket_text: str
	customer_id: str
	refund_amount: float
	customer: dict
	triage: dict
	route: str
	search_query: str
	tried_queries: Annotated[list[str], operator.add]
	retrieved: list[dict]
	retrieval_ok: bool
	draft_reply: str
	approval: dict
	resolution: dict
	notes: Annotated[list[str], operator.add]


def _ticket_with_customer(state: TicketState) -> str:
	return (
		f"{state['ticket_text']}\n\n"
		f"Customer record: {json.dumps(state['customer'], sort_keys=True)}"
	)


def look_up_customer_node(state: TicketState) -> dict:
	record = look_up_customer(state["customer_id"])
	outcome = "found" if record.get("found") else "not found"
	return {
		"customer": record,
		"notes": [f"looked up {state['customer_id']}: {outcome}"],
	}


def triage_ticket_node(state: TicketState) -> dict:
	result = triage(_ticket_with_customer(state))
	return {
		"triage": result.model_dump(mode="json"),
		"notes": [f"triaged as {result.category.value}/{result.priority.value}"],
	}


_ROUTE_NOTE = {
	QueryRoute.direct.value: "routed to a direct reply (no retrieval needed)",
	QueryRoute.retrieve.value: "routed to a single retrieval",
	QueryRoute.iterative.value: "routed to iterative retrieval",
}
def classify_query_node(state: TicketState, classify=None) -> dict:
	fn = classify if classify is not None else classify_query
	route = fn(state["ticket_text"])
	note = _ROUTE_NOTE.get(route, _ROUTE_NOTE[QueryRoute.iterative.value])
	return {"route": route, "notes": [note]}


_PROCESS_KB: Optional[KnowledgeBase] = None


def _process_kb() -> KnowledgeBase:
	global _PROCESS_KB
	if _PROCESS_KB is None:
		_PROCESS_KB = KnowledgeBase.build(CORPUS_DIR, fastembed_embedder())
	return _PROCESS_KB


def formulate_query_node(state: TicketState, formulate=None) -> dict:
	fn = formulate if formulate is not None else formulate_query
	tried = state.get("tried_queries") or []
	weak = format_passages(state.get("retrieved") or []) if tried else ""
	query = fn(state["ticket_text"], tried_queries=tried, weak_passages=weak)
	n = len(tried) + 1
	note = f"reworded the search (try {n}): {query!r}" if tried else f"search query: {query!r}"
	return {"search_query": query, "tried_queries": [query], "notes": [note]}


def retrieve_knowledge_node(
	state: TicketState, kb: Optional[KnowledgeBase] = None, *, k: int = 3
) -> dict:
	store = kb if kb is not None else _process_kb()
	query = state.get("search_query") or state["ticket_text"]
	hits = store.search(query, k=k)
	best = hits[0].score if hits else 0.0
	retrieved = [
		{"source": h.source, "ordinal": h.ordinal, "text": h.text, "score": h.score}
		for h in hits
	]
	if not hits:
		note = "retrieved nothing: the knowledge base is empty"
	elif best < LOW_CONFIDENCE:
		note = (
			f"retrieved {len(hits)} passages but the best only scored {best:.2f} "
			f"(under {LOW_CONFIDENCE}, so likely not covered)"
		)
	else:
		note = f"retrieved {len(hits)} passages (best [{hits[0].source}] at {best:.2f})"
	return {"retrieved": retrieved, "notes": [note]}


def critique_retrieval_node(state: TicketState) -> dict:
	hits = state.get("retrieved") or []
	best = hits[0]["score"] if hits else 0.0
	ok = best >= LOW_CONFIDENCE
	attempts = len(state.get("tried_queries") or [])
	single_shot = state.get("route") == QueryRoute.retrieve.value
	if ok:
		note = f"critique: retrieval is sufficient (best {best:.2f})"
	elif single_shot:
		note = f"critique: weak (best {best:.2f}); single-retrieval route, drafting anyway"
	elif attempts >= MAX_RETRIEVAL_ATTEMPTS:
		note = (
			f"critique: still weak after {attempts} tries (best {best:.2f}); "
			"drafting a decline"
		)
	else:
		note = f"critique: weak (best {best:.2f}); rewording and trying again"
	return {"retrieval_ok": ok, "notes": [note]}


def draft_reply_node(state: TicketState, writer: StreamWriter = _no_writer) -> dict:
	context = (
		f"Triaged as {state['triage'].get('category')} / "
		f"{state['triage'].get('priority')} priority."
	)
	knowledge = format_passages(state.get("retrieved") or [])
	text = stream_reply(
		state["ticket_text"],
		on_chunk=lambda chunk: writer({"draft_chunk": chunk}),
		context=context,
		knowledge=knowledge,
	)
	note = "drafted a grounded reply" if knowledge else "drafted a reply"
	return {"draft_reply": text, "notes": [note]}


def check_policy_node(state: TicketState) -> dict:
	approval = approval_for_state(state)
	return {
		"approval": {
			"needs_human": approval.needs_human,
			"approver": approval.approver,
			"reason": approval.reason,
		},
		"notes": [
			f"policy: {'needs ' + approval.approver if approval.needs_human else 'no human needed'}"
			f" ({approval.reason})"
		],
	}


def escalate_node(state: TicketState) -> dict:
	required = state["approval"].get("approver", "unknown")
	decision = interrupt(
		{
			"question": f"Approve this reply? Requires: {required}",
			"ticket_id": state["ticket_id"],
			"approver_required": required,
			"why": state["approval"].get("reason", ""),
			"amount": state.get("refund_amount", 0.0),
			"account": (
				f"{state['customer_id']} on the {state['customer'].get('plan', 'unknown')} plan, "
				f"{state['customer'].get('past_refunds_90d', '?')} refunds in 90 days"
			),
			"draft_reply": state["draft_reply"],
		}
	)

	if isinstance(decision, dict):
		claimed = bool(decision.get("approved"))
		reviewer = decision.get("by", "unknown")
		role = decision.get("role")
	else:
		claimed, reviewer, role = bool(decision), "unknown", None

	authorised = is_authorised(required, role)
	approved = bool(claimed and authorised)

	if not authorised:
		note = f"{reviewer} ({role or 'no role given'}) may not approve this: {required} required"
	else:
		note = f"{reviewer} {'approved' if approved else 'rejected'} the draft"

	return {
		"resolution": {
			"path": "escalated",
			"awaiting_human": False,
			"approved": approved,
			"authorised": authorised,
			"approver_required": required,
			"reviewed_by": reviewer,
			"reviewer_role": role,
			"owner": state["triage"].get("suggested_owner", "support-team"),
		},
		"notes": [note],
	}


_PROCESS_LEDGER: Optional[Ledger] = None


def _process_ledger() -> Ledger:
	global _PROCESS_LEDGER
	if _PROCESS_LEDGER is None:
		_PROCESS_LEDGER = Ledger.in_memory()
	return _PROCESS_LEDGER


def auto_approve_node(state: TicketState) -> dict:
	return {
		"resolution": {
			"path": "auto_approved",
			"awaiting_human": False,
			"approved": True,
			"authorised": True,
			"approver_required": state["approval"].get("approver", "scoutbot"),
			"reviewed_by": "scoutbot",
			"owner": state["triage"].get("suggested_owner", "support-team"),
		},
		"notes": ["auto-approved by policy, no human needed"],
	}


def send_reply_node(
	state: TicketState,
	ledger: Optional[Ledger] = None,
	fail_after_send: int = 0,
) -> dict:
	resolution = state.get("resolution") or {}
	if not resolution.get("approved"):
		reason = "not approved" if resolution.get("authorised", True) else "not authorised"
		return {"notes": [f"nothing sent: {reason}"]}

	outcome = send_reply(
		ticket_id=state["ticket_id"],
		text=state["draft_reply"],
		ledger=ledger if ledger is not None else _process_ledger(),
		fail_after_send=fail_after_send,
	)
	if outcome["skipped"]:
		return {
			"notes": [
				f"reply already sent for {state['ticket_id']}, so this attempt sent nothing"
			]
		}
	return {"notes": [f"reply sent to the customer (ledger key {outcome['key']})"]}
