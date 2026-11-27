import os
from typing import Callable, Optional, Sequence

from anthropic import Anthropic

from .schema import QueryRoute, TicketTriage

MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-haiku-4-5")

TRIAGE_TOOL = {
	"name": "triage_ticket",
	"description": "Record the triage decision for a single support ticket.",
	"input_schema": TicketTriage.model_json_schema(),
}


class TriageError(RuntimeError):
	pass


def _client() -> Anthropic:
	return Anthropic()


def _request_triage(ticket_text: str) -> TicketTriage:
	response = _client().messages.create(
		model=MODEL,
		max_tokens=1024,
		system="You triage support tickets by calling triage_ticket exactly once.",
		messages=[{"role": "user", "content": ticket_text}],
		tools=[TRIAGE_TOOL],
		tool_choice={"type": "tool", "name": "triage_ticket"},
	)
	tool_use_blocks = [block for block in response.content if block.type == "tool_use"]
	if not tool_use_blocks:
		raise TriageError("Model did not call triage_ticket.")
	return TicketTriage.model_validate(tool_use_blocks[0].input)


def triage(ticket_text: str) -> TicketTriage:
	try:
		return _request_triage(ticket_text)
	except Exception:
		try:
			return _request_triage(ticket_text)
		except Exception as exc:
			raise TriageError(f"triage() failed twice for ticket: {ticket_text!r}") from exc


ROUTER_SYSTEM = (
	"You are a router for a customer-support assistant that has a policy knowledge base. "
	"Decide how much retrieval a ticket needs and answer with exactly one word:\n"
	"- direct: the ticket needs no policy lookup at all - a greeting, a thank-you, an "
	"acknowledgement ('that's all, thanks'), or small talk that courtesy alone answers.\n"
	"- retrieve: a clear, single-topic policy question that one good search can answer, like "
	"'how long do refunds take?' or 'is shipping free over fifty euros?'.\n"
	"- iterative: anything vague, multi-part, oblique, or specific to this customer's account, "
	"where the first search might miss and the assistant should be able to reword and search "
	"again.\n"
	"Answer with only one of these words: direct, retrieve, iterative. When you are unsure, "
	"answer iterative - it is always safe to search harder, never safe to skip retrieval on a real "
	"question."
)
def _route_label(response) -> str:
	parts = [block.text for block in response.content if getattr(block, "type", "") == "text"]
	word = " ".join(parts).strip().lower()
	for route in QueryRoute:
		if route.value in word:
			return route.value
	return QueryRoute.iterative.value


def classify_query(ticket_text: str) -> str:
	response = _client().messages.create(
		model=MODEL,
		max_tokens=16,
		system=ROUTER_SYSTEM,
		messages=[{"role": "user", "content": f"Ticket:\n{ticket_text}"}],
	)
	return _route_label(response)


QUERY_SYSTEM = (
	"You turn a customer support ticket into a short search query for a policy knowledge "
	"base. Return only the query, a handful of keywords or a short phrase naming the policy "
	"topic the customer is really asking about. No punctuation, no explanation, no quotes. "
	"A ticket about a late refund becomes something like: refund processing time."
)
REQUERY_SYSTEM = (
	"You are rewriting a policy-knowledge-base search query that did not find a good answer. "
	"You are given the ticket, the queries already tried, and the weak passages they returned. "
	"Return only a single new query, worded differently from the ones already tried, that might "
	"surface a better passage. A handful of keywords or a short phrase. No punctuation, no "
	"explanation, no quotes. Try a synonym, a broader term, or the specific policy area."
)
def _query_text(response) -> str:
	parts = [block.text for block in response.content if getattr(block, "type", "") == "text"]
	return " ".join(parts).strip().splitlines()[0].strip() if parts else ""


def formulate_query(
	ticket_text: str,
	tried_queries: Sequence[str] = (),
	weak_passages: str = "",
) -> str:
	if tried_queries:
		user = (
			f"Ticket:\n{ticket_text}\n\n"
			f"Queries already tried: {', '.join(tried_queries)}\n\n"
			f"Weak passages they returned:\n{weak_passages or '(nothing useful)'}"
		)
		system = REQUERY_SYSTEM
	else:
		user = f"Ticket:\n{ticket_text}"
		system = QUERY_SYSTEM
	response = _client().messages.create(
		model=MODEL,
		max_tokens=64,
		system=system,
		messages=[{"role": "user", "content": user}],
	)
	return _query_text(response) or ticket_text


DRAFT_SYSTEM = (
	"You draft short replies to customer support tickets, for a human to review before "
	"sending. Three or four sentences. Acknowledge the problem, say what happens next, "
	"and promise nothing you weren't told. No greeting or sign-off boilerplate."
)

GROUNDED_DRAFT_SYSTEM = (
	"You draft short replies to customer support tickets, for a human to review before "
	"sending. Three or four sentences. Acknowledge the problem, say what happens next, and "
	"no greeting or sign-off boilerplate.\n\n"
	"You are given the only policy passages you may rely on, each tagged with its source in "
	"square brackets. Ground every factual claim about our policy in those passages and cite "
	"the source you used in brackets, like [refunds], right where you use it. Do not add "
	"numbers, timeframes or promises that are not in the passages. If the passages do not "
	"answer the question, say a teammate will follow up rather than inventing an answer, and "
	"do not cite anything."
)
def _passages_block(knowledge: str) -> str:
	return f"Policy passages you may cite:\n{knowledge}" if knowledge.strip() else ""


def stream_reply(
	ticket_text: str,
	on_chunk: Optional[Callable[[str], None]] = None,
	context: str = "",
	knowledge: str = "",
) -> str:
	pieces = []
	grounded = bool(knowledge.strip())
	prompt = "\n\n".join(
		part for part in (ticket_text, context, _passages_block(knowledge)) if part.strip()
	)
	with _client().messages.stream(
		model=MODEL,
		max_tokens=512,
		system=GROUNDED_DRAFT_SYSTEM if grounded else DRAFT_SYSTEM,
		messages=[{"role": "user", "content": prompt}],
	) as stream:
		for text in stream.text_stream:
			pieces.append(text)
			if on_chunk is not None:
				on_chunk(text)
	return "".join(pieces)
