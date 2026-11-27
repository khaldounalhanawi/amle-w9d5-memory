import sqlite3
from functools import partial
from pathlib import Path
from typing import Optional, Union

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy
from opentelemetry.trace import Tracer

from .knowledge import MAX_RETRIEVAL_ATTEMPTS, KnowledgeBase
from .notify import Ledger
from .nodes import (
	TicketState,
	auto_approve_node,
	check_policy_node,
	classify_query_node,
	critique_retrieval_node,
	draft_reply_node,
	escalate_node,
	formulate_query_node,
	look_up_customer_node,
	retrieve_knowledge_node,
	send_reply_node,
	triage_ticket_node,
)
from .schema import QueryRoute
from .tracing import trace_node

SEND_RETRY_POLICY = RetryPolicy(max_attempts=3, initial_interval=0.1, backoff_factor=2.0)


def route_query(state: TicketState) -> str:
	route = state.get("route")
	if route in (QueryRoute.direct.value, QueryRoute.retrieve.value):
		return route
	return QueryRoute.iterative.value


def route_after_critique(state: TicketState) -> str:
	if state.get("retrieval_ok"):
		return "draft_reply"
	if state.get("route") == QueryRoute.retrieve.value:
		return "draft_reply"
	if len(state.get("tried_queries") or []) >= MAX_RETRIEVAL_ATTEMPTS:
		return "draft_reply"
	return "reformulate"


def route_on_approval(state: TicketState) -> str:
	return "escalate" if state["approval"].get("needs_human") else "auto_approve"


def ticket_graph_builder(
	ledger: Optional[Ledger] = None,
	fail_after_send: int = 0,
	tracer: Optional[Tracer] = None,
	kb: Optional[KnowledgeBase] = None,
	formulate=None,
	classify=None,
) -> StateGraph:
	def node(name: str, action):
		return trace_node(action, name, tracer) if tracer is not None else action

	builder = StateGraph(TicketState)

	builder.add_node("look_up_customer", node("look_up_customer", look_up_customer_node))
	builder.add_node("triage_ticket", node("triage_ticket", triage_ticket_node))
	builder.add_node(
		"classify_query",
		node("classify_query", partial(classify_query_node, classify=classify)),
	)
	builder.add_node(
		"formulate_query",
		node("formulate_query", partial(formulate_query_node, formulate=formulate)),
	)
	builder.add_node(
		"retrieve_knowledge",
		node("retrieve_knowledge", partial(retrieve_knowledge_node, kb=kb)),
	)
	builder.add_node(
		"critique_retrieval", node("critique_retrieval", critique_retrieval_node)
	)
	builder.add_node("draft_reply", node("draft_reply", draft_reply_node))
	builder.add_node("check_policy", node("check_policy", check_policy_node))
	builder.add_node("escalate", node("escalate", escalate_node))
	builder.add_node("auto_approve", node("auto_approve", auto_approve_node))
	builder.add_node(
		"send_reply",
		node(
			"send_reply",
			partial(send_reply_node, ledger=ledger, fail_after_send=fail_after_send),
		),
		retry_policy=SEND_RETRY_POLICY,
	)

	builder.add_edge(START, "look_up_customer")
	builder.add_edge("look_up_customer", "triage_ticket")
	builder.add_edge("triage_ticket", "classify_query")
	builder.add_conditional_edges(
		"classify_query",
		route_query,
		{
			QueryRoute.direct.value: "draft_reply",
			QueryRoute.retrieve.value: "formulate_query",
			QueryRoute.iterative.value: "formulate_query",
		},
	)
	builder.add_edge("formulate_query", "retrieve_knowledge")
	builder.add_edge("retrieve_knowledge", "critique_retrieval")
	builder.add_conditional_edges(
		"critique_retrieval",
		route_after_critique,
		{"reformulate": "formulate_query", "draft_reply": "draft_reply"},
	)
	builder.add_edge("draft_reply", "check_policy")
	builder.add_conditional_edges(
		"check_policy",
		route_on_approval,
		{"escalate": "escalate", "auto_approve": "auto_approve"},
	)
	builder.add_edge("escalate", "send_reply")
	builder.add_edge("auto_approve", "send_reply")
	builder.add_edge("send_reply", END)
	return builder


def build_ticket_graph(
	checkpointer: Optional[BaseCheckpointSaver] = None,
	ledger: Optional[Ledger] = None,
	fail_after_send: int = 0,
	tracer: Optional[Tracer] = None,
	kb: Optional[KnowledgeBase] = None,
	formulate=None,
	classify=None,
):
	builder = ticket_graph_builder(
		ledger=ledger,
		fail_after_send=fail_after_send,
		tracer=tracer,
		kb=kb,
		formulate=formulate,
		classify=classify,
	)
	return builder.compile(checkpointer=checkpointer or InMemorySaver())


def sqlite_checkpointer(db_path: Union[str, Path]) -> SqliteSaver:
	return SqliteSaver(sqlite3.connect(str(db_path), check_same_thread=False))


def thread_config(thread_id: str) -> dict:
	return {"configurable": {"thread_id": thread_id}}


def initial_state(
	ticket_text: str,
	customer_id: str,
	ticket_id: Optional[str] = None,
	refund_amount: float = 0.0,
) -> TicketState:
	return {
		"ticket_id": ticket_id or "",
		"ticket_text": ticket_text,
		"customer_id": customer_id,
		"refund_amount": float(refund_amount),
		"customer": {},
		"triage": {},
		"route": "",
		"search_query": "",
		"tried_queries": [],
		"retrieved": [],
		"retrieval_ok": False,
		"draft_reply": "",
		"approval": {},
		"resolution": {},
		"notes": [],
	}


def run_ticket_graph(
	ticket_text: str,
	customer_id: str,
	ticket_id: Optional[str] = None,
	refund_amount: float = 0.0,
) -> TicketState:
	graph = build_ticket_graph()
	return graph.invoke(
		initial_state(ticket_text, customer_id, ticket_id, refund_amount),
		thread_config(ticket_id or "unnamed-run"),
	)
