from types import SimpleNamespace
from unittest.mock import patch

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from scoutbot import graph as graph_module
from scoutbot import nodes as nodes_module
from scoutbot import notify
from scoutbot.graph import (
	TicketState,
	build_ticket_graph,
	check_policy_node,
	classify_query_node,
	critique_retrieval_node,
	draft_reply_node,
	formulate_query_node,
	initial_state,
	look_up_customer_node,
	retrieve_knowledge_node,
	route_after_critique,
	route_on_approval,
	route_query,
	run_ticket_graph,
	send_reply_node,
	sqlite_checkpointer,
	thread_config,
	ticket_graph_builder,
)
from scoutbot.knowledge import MAX_RETRIEVAL_ATTEMPTS, Chunk, KnowledgeBase
from scoutbot.notify import Ledger
from scoutbot.schema import QueryRoute

_AXES = ["refund", "shipping", "warranty", "billing"]
_AXIS_WORDS = {
	"refund": ("refund", "refunds", "money", "returned"),
	"shipping": ("shipping", "delivery", "deliver", "ship"),
	"warranty": ("warranty", "broken", "defect", "defective"),
	"billing": ("billing", "charged", "charge", "duplicate", "twice", "invoice"),
}


def keyword_embedder(texts):
	import numpy as np

	vecs = []
	for text in texts:
		low = text.lower()
		vec = np.array(
			[1.0 if any(w in low for w in _AXIS_WORDS[axis]) else 0.0 for axis in _AXES],
			dtype=np.float32,
		)
		if not vec.any():
			vec = np.ones(len(_AXES), dtype=np.float32)
		vecs.append(vec)
	return vecs


def _fake_kb() -> KnowledgeBase:
	kb = KnowledgeBase(keyword_embedder)
	kb.index(
		[
			Chunk("refunds", 0, "refunds are issued within five business days"),
			Chunk("shipping", 0, "shipping is free over fifty euros"),
			Chunk("warranty", 0, "the warranty covers manufacturing defects"),
			Chunk("billing", 0, "a duplicate charge is reversed within two days"),
		]
	)
	return kb


def echo_formulate(ticket_text, tried_queries=(), weak_passages=""):
	return ticket_text


def route_iterative(ticket_text):
	return QueryRoute.iterative.value

VALID_TRIAGE = {"category": "billing", "priority": "high", "suggested_owner": "billing-team"}
LOW_TRIAGE = {"category": "technical", "priority": "low", "suggested_owner": "support-team"}

DRAFT_CHUNKS = ["Thanks for flagging this. ", "We're looking into the duplicate charge now."]
DRAFT_TEXT = "".join(DRAFT_CHUNKS)

POLICY_NOTE_HIGH = "policy: needs support_lead (triaged high priority, so a person should see it)"
POLICY_NOTE_NONE = (
	"policy: no human needed (EUR 0.00 on a clean account, under every threshold)"
)

RETRIEVE_NOTE_BILLING = "retrieved 3 passages (best [billing] at 1.00)"

QUERY_NOTE_BILLING = "search query: 'I was charged twice.'"
CRITIQUE_NOTE_OK = "critique: retrieval is sufficient (best 1.00)"

ROUTE_NOTE_ITERATIVE = "routed to iterative retrieval"


@pytest.fixture(autouse=True)
def _fresh_ledger():
	nodes_module._PROCESS_LEDGER = None
	nodes_module._PROCESS_KB = _fake_kb()
	_real_formulate = nodes_module.formulate_query
	nodes_module.formulate_query = echo_formulate
	_real_classify = nodes_module.classify_query
	nodes_module.classify_query = route_iterative
	notify.reset_flaky_counter()
	yield
	nodes_module._PROCESS_LEDGER = None
	nodes_module._PROCESS_KB = None
	nodes_module.formulate_query = _real_formulate
	nodes_module.classify_query = _real_classify
	notify.reset_flaky_counter()


def _fake_response(input_dict: dict = None):
	block = SimpleNamespace(
		type="tool_use", name="triage_ticket", input=input_dict or VALID_TRIAGE
	)
	return SimpleNamespace(content=[block])


class _FakeStream:
	def __init__(self, chunks=None):
		self._chunks = chunks or DRAFT_CHUNKS

	def __enter__(self):
		return SimpleNamespace(text_stream=iter(self._chunks))

	def __exit__(self, *exc_info):
		return False


def _wire(mock_client, triage_input: dict = None):
	mock_client.return_value.messages.create.return_value = _fake_response(triage_input)
	mock_client.return_value.messages.stream.return_value = _FakeStream()
	return mock_client.return_value.messages


def _boom(state):
	raise RuntimeError("the box restarted")


@patch("scoutbot.core._client")
def test_graph_runs_its_nodes_and_fills_every_declared_field(mock_client):
	_wire(mock_client)

	final = run_ticket_graph("I was charged twice.", customer_id="1001", ticket_id="T-3001")

	assert final["customer"]["found"] is True
	assert final["customer"]["plan"] == "pro"
	assert final["triage"] == VALID_TRIAGE
	assert final["draft_reply"] == DRAFT_TEXT
	assert final["approval"]["needs_human"] is True
	assert final["ticket_id"] == "T-3001"
	assert final["customer_id"] == "1001"


@patch("scoutbot.core._client")
def test_notes_accumulate_across_nodes_because_of_the_reducer(mock_client):
	_wire(mock_client)

	final = run_ticket_graph("I was charged twice.", customer_id="1001")

	assert final["notes"] == [
		"looked up 1001: found",
		"triaged as billing/high",
		ROUTE_NOTE_ITERATIVE,
		QUERY_NOTE_BILLING,
		RETRIEVE_NOTE_BILLING,
		CRITIQUE_NOTE_OK,
		"drafted a grounded reply",
		POLICY_NOTE_HIGH,
	]


@patch("scoutbot.core._client")
def test_plain_field_is_replaced_not_merged(mock_client):
	_wire(mock_client)
	start = initial_state("I was charged twice.", customer_id="1001")
	start["customer"] = {"stale": "should be gone"}

	final = build_ticket_graph().invoke(start, thread_config("T-plain"))

	assert "stale" not in final["customer"]
	assert final["customer"]["customer_id"] == "1001"


@patch("scoutbot.core._client")
def test_second_node_reads_what_the_first_node_wrote(mock_client):
	messages = _wire(mock_client)

	run_ticket_graph("I was charged twice.", customer_id="1001")

	prompt = messages.create.call_args.kwargs["messages"][0]["content"]
	assert "I was charged twice." in prompt
	assert "Customer record:" in prompt
	assert '"plan": "pro"' in prompt


@patch("scoutbot.core._client")
def test_streaming_yields_one_update_per_node_in_order(mock_client):
	_wire(mock_client)
	graph = build_ticket_graph()

	chunks = list(
		graph.stream(
			initial_state("I was charged twice.", "1001"),
			thread_config("T-order"),
			stream_mode="updates",
		)
	)

	assert [name for chunk in chunks for name in chunk] == [
		"look_up_customer",
		"triage_ticket",
		"classify_query",
		"formulate_query",
		"retrieve_knowledge",
		"critique_retrieval",
		"draft_reply",
		"check_policy",
		"__interrupt__",
	]
	assert set(chunks[0]["look_up_customer"]) == {"customer", "notes"}
	assert set(chunks[1]["triage_ticket"]) == {"triage", "notes"}
	assert set(chunks[2]["classify_query"]) == {"route", "notes"}
	assert set(chunks[3]["formulate_query"]) == {"search_query", "tried_queries", "notes"}
	assert set(chunks[4]["retrieve_knowledge"]) == {"retrieved", "notes"}
	assert set(chunks[5]["critique_retrieval"]) == {"retrieval_ok", "notes"}
	assert set(chunks[7]["check_policy"]) == {"approval", "notes"}


@patch("scoutbot.core._client")
def test_unknown_customer_still_reaches_the_triage_node(mock_client):
	_wire(mock_client)

	final = run_ticket_graph("Who am I?", customer_id="does-not-exist")

	assert final["customer"] == {"found": False, "customer_id": "does-not-exist"}
	assert final["notes"][0] == "looked up does-not-exist: not found"
	assert final["triage"] == VALID_TRIAGE


def test_node_returns_only_the_fields_it_changed():
	state: TicketState = initial_state("Some ticket", customer_id="1001")

	update = look_up_customer_node(state)

	assert set(update) == {"customer", "notes"}
	assert "ticket_text" not in update


def test_check_policy_records_the_decision_and_the_rule_behind_it():
	state = initial_state("I want a refund.", "1001", "T-policy", refund_amount=900.0)
	state["customer"] = {"plan": "pro", "past_refunds_90d": 2}
	state["triage"] = VALID_TRIAGE

	update = check_policy_node(state)

	assert update["approval"]["needs_human"] is True
	assert update["approval"]["approver"] == "billing_manager"
	assert "900.00" in update["approval"]["reason"]
	assert "billing_manager" in update["notes"][0]


def test_the_router_only_reads_the_decision_it_was_given():
	state = initial_state("I want a refund.", customer_id="1001")

	state["approval"] = {"needs_human": True, "approver": "billing_manager"}
	assert route_on_approval(state) == "escalate"

	state["approval"] = {"needs_human": False, "approver": "scoutbot"}
	assert route_on_approval(state) == "auto_approve"


@patch("scoutbot.core._client")
def test_a_large_refund_needs_a_billing_manager_end_to_end(mock_client):
	_wire(mock_client)
	graph = build_ticket_graph()
	config = thread_config("T-big")

	final = graph.invoke(
		initial_state("I want a refund.", "1001", "T-big", refund_amount=900.0), config
	)

	assert final["approval"]["approver"] == "billing_manager"
	assert final["__interrupt__"][0].value["approver_required"] == "billing_manager"


@patch("scoutbot.core._client")
def test_a_ticket_that_needs_a_human_stops_at_the_escalate_node(mock_client):
	_wire(mock_client)
	graph = build_ticket_graph()
	config = thread_config("T-high")

	final = graph.invoke(initial_state("I was charged twice.", "1001", "T-high"), config)

	assert "__interrupt__" in final
	assert final["resolution"] == {}
	assert graph.get_state(config).next == ("escalate",)


@patch("scoutbot.core._client")
def test_a_ticket_the_policy_clears_runs_all_the_way_through_and_sends(mock_client):
	_wire(mock_client, LOW_TRIAGE)

	final = run_ticket_graph("How do I export a CSV?", customer_id="1001", ticket_id="T-low")

	assert "__interrupt__" not in final
	assert final["approval"]["needs_human"] is False
	assert final["resolution"]["path"] == "auto_approved"
	assert final["resolution"]["reviewed_by"] == "scoutbot"
	assert final["notes"][-1] == "reply sent to the customer (ledger key T-low:send_reply)"


@patch("scoutbot.core._client")
def test_draft_chunks_arrive_as_custom_events_before_the_node_finishes(mock_client):
	_wire(mock_client)
	graph = build_ticket_graph()

	seen = []
	for mode, chunk in graph.stream(
		initial_state("I was charged twice.", "1001", "T-stream"),
		thread_config("T-stream"),
		stream_mode=["updates", "custom"],
	):
		if mode == "custom":
			seen.append(("chunk", chunk["draft_chunk"]))
		else:
			seen.append(("node", next(iter(chunk))))

	assert ("chunk", DRAFT_CHUNKS[0]) in seen
	assert ("chunk", DRAFT_CHUNKS[1]) in seen
	assert seen.index(("chunk", DRAFT_CHUNKS[-1])) < seen.index(("node", "draft_reply"))


@patch("scoutbot.core._client")
def test_the_streaming_node_is_still_an_ordinary_function(mock_client):
	_wire(mock_client)
	state = initial_state("I was charged twice.", "1001")
	state["triage"] = VALID_TRIAGE

	update = draft_reply_node(state)

	assert update["draft_reply"] == DRAFT_TEXT
	assert update["notes"] == ["drafted a reply"]


@patch("scoutbot.core._client")
def test_a_test_can_collect_the_events_a_node_emits_without_a_graph(mock_client):
	_wire(mock_client)
	state = initial_state("I was charged twice.", "1001")
	state["triage"] = VALID_TRIAGE
	collected = []

	draft_reply_node(state, collected.append)

	assert collected == [{"draft_chunk": chunk} for chunk in DRAFT_CHUNKS]


@patch("scoutbot.core._client")
def test_the_draft_prompt_carries_the_triage_result_and_the_passages(mock_client):
	messages = _wire(mock_client)

	run_ticket_graph("I was charged twice.", customer_id="1001")

	prompt = messages.stream.call_args.kwargs["messages"][0]["content"]
	assert "I was charged twice." in prompt
	assert "billing" in prompt
	assert "high priority" in prompt
	assert "[billing] a duplicate charge is reversed within two days" in prompt


def test_retrieve_knowledge_node_ranks_writes_dicts_and_notes_confidence():
	state = initial_state("my card was charged twice for one order", "1001", "T-ret")

	update = retrieve_knowledge_node(state, kb=_fake_kb())

	assert set(update) == {"retrieved", "notes"}
	assert [type(p) for p in update["retrieved"]] == [dict, dict, dict]
	assert update["retrieved"][0]["source"] == "billing"
	assert update["retrieved"][0]["score"] == pytest.approx(1.0)
	assert update["notes"] == ["retrieved 3 passages (best [billing] at 1.00)"]


def test_retrieve_knowledge_node_flags_a_low_confidence_miss():
	kb = KnowledgeBase(keyword_embedder)
	kb.index([Chunk("refunds", 0, "refunds are issued within five business days")])
	state = initial_state("why was my card charged twice", "1001", "T-miss")

	update = retrieve_knowledge_node(state, kb=kb)

	assert update["retrieved"][0]["source"] == "refunds"
	assert update["retrieved"][0]["score"] == pytest.approx(0.0)
	assert update["notes"] == [
		"retrieved 1 passages but the best only scored 0.00 (under 0.5, so likely not covered)"
	]


@patch("scoutbot.core._client")
def test_draft_grounds_on_passages_and_switches_to_the_grounded_system_prompt(mock_client):
	from scoutbot.core import GROUNDED_DRAFT_SYSTEM

	messages = _wire(mock_client)
	state = initial_state("I was charged twice.", "1001", "T-ground")
	state["triage"] = VALID_TRIAGE
	state["retrieved"] = [
		{"source": "billing", "ordinal": 0, "text": "a duplicate charge is reversed", "score": 1.0}
	]

	update = draft_reply_node(state)

	assert messages.stream.call_args.kwargs["system"] == GROUNDED_DRAFT_SYSTEM
	prompt = messages.stream.call_args.kwargs["messages"][0]["content"]
	assert "[billing] a duplicate charge is reversed" in prompt
	assert update["notes"] == ["drafted a grounded reply"]


@patch("scoutbot.core._client")
def test_draft_without_passages_stays_ungrounded(mock_client):
	from scoutbot.core import DRAFT_SYSTEM

	messages = _wire(mock_client)
	state = initial_state("I was charged twice.", "1001", "T-plain-draft")
	state["triage"] = VALID_TRIAGE

	update = draft_reply_node(state)

	assert messages.stream.call_args.kwargs["system"] == DRAFT_SYSTEM
	assert update["notes"] == ["drafted a reply"]


def _scripted_formulate(*queries):
	def fn(ticket_text, tried_queries=(), weak_passages=""):
		return queries[min(len(tried_queries), len(queries) - 1)]

	return fn


def _billing_only_kb() -> KnowledgeBase:
	kb = KnowledgeBase(keyword_embedder)
	kb.index([Chunk("billing", 0, "a duplicate charge is reversed within two days")])
	return kb


def test_formulate_query_node_opens_with_the_ticket_and_records_it():
	seen = {}

	def spy(ticket_text, tried_queries=(), weak_passages=""):
		seen["ticket"] = ticket_text
		seen["tried"] = list(tried_queries)
		seen["weak"] = weak_passages
		return "duplicate charge reversal"

	state = initial_state("I was charged twice.", "1001", "T-formulate")

	update = formulate_query_node(state, formulate=spy)

	assert seen == {"ticket": "I was charged twice.", "tried": [], "weak": ""}
	assert update["search_query"] == "duplicate charge reversal"
	assert update["tried_queries"] == ["duplicate charge reversal"]
	assert update["notes"] == ["search query: 'duplicate charge reversal'"]


def test_formulate_query_node_rewords_using_what_already_failed():
	seen = {}

	def spy(ticket_text, tried_queries=(), weak_passages=""):
		seen["tried"] = list(tried_queries)
		seen["weak"] = weak_passages
		return "second attempt query"

	state = initial_state("I was charged twice.", "1001", "T-reword")
	state["tried_queries"] = ["first attempt query"]
	state["retrieved"] = [
		{"source": "shipping", "ordinal": 0, "text": "shipping is free over fifty euros", "score": 0.1}
	]

	update = formulate_query_node(state, formulate=spy)

	assert seen["tried"] == ["first attempt query"]
	assert "[shipping] shipping is free over fifty euros" in seen["weak"]
	assert update["search_query"] == "second attempt query"
	assert update["tried_queries"] == ["second attempt query"]
	assert update["notes"] == ["reworded the search (try 2): 'second attempt query'"]


def test_critique_passes_a_confident_retrieval():
	state = initial_state("I was charged twice.", "1001", "T-crit-ok")
	state["tried_queries"] = ["charged twice"]
	state["retrieved"] = [{"source": "billing", "ordinal": 0, "text": "...", "score": 0.9}]

	update = critique_retrieval_node(state)

	assert update["retrieval_ok"] is True
	assert update["notes"] == ["critique: retrieval is sufficient (best 0.90)"]


def test_critique_flags_a_weak_retrieval_that_still_has_tries_left():
	state = initial_state("I was charged twice.", "1001", "T-crit-weak")
	state["tried_queries"] = ["charged twice"]
	state["retrieved"] = [{"source": "shipping", "ordinal": 0, "text": "...", "score": 0.1}]

	update = critique_retrieval_node(state)

	assert update["retrieval_ok"] is False
	assert update["notes"] == ["critique: weak (best 0.10); rewording and trying again"]


def test_critique_gives_up_once_the_attempt_bound_is_reached():
	state = initial_state("I was charged twice.", "1001", "T-crit-giveup")
	state["tried_queries"] = ["q"] * MAX_RETRIEVAL_ATTEMPTS
	state["retrieved"] = [{"source": "shipping", "ordinal": 0, "text": "...", "score": 0.1}]

	update = critique_retrieval_node(state)

	assert update["retrieval_ok"] is False
	assert update["notes"] == [
		f"critique: still weak after {MAX_RETRIEVAL_ATTEMPTS} tries (best 0.10); drafting a decline"
	]


def test_route_after_critique_covers_its_three_exits():
	assert route_after_critique({"retrieval_ok": True, "tried_queries": ["a"]}) == "draft_reply"
	assert (
		route_after_critique({"retrieval_ok": False, "tried_queries": ["a"]}) == "reformulate"
	)
	exhausted = {"retrieval_ok": False, "tried_queries": ["q"] * MAX_RETRIEVAL_ATTEMPTS}
	assert route_after_critique(exhausted) == "draft_reply"


@patch("scoutbot.core._client")
def test_a_weak_first_query_rewords_and_a_second_search_succeeds(mock_client):
	_wire(mock_client)
	graph = build_ticket_graph(
		kb=_billing_only_kb(),
		formulate=_scripted_formulate("where is my delivery", "why was I charged twice"),
	)

	final = graph.invoke(
		initial_state("I was charged twice.", "1001", "T-loop"), thread_config("T-loop")
	)

	assert final["tried_queries"] == ["where is my delivery", "why was I charged twice"]
	assert final["search_query"] == "why was I charged twice"
	assert final["retrieval_ok"] is True
	assert final["draft_reply"] == DRAFT_TEXT
	assert final["notes"] == [
		"looked up 1001: found",
		"triaged as billing/high",
		ROUTE_NOTE_ITERATIVE,
		"search query: 'where is my delivery'",
		"retrieved 1 passages but the best only scored 0.00 (under 0.5, so likely not covered)",
		"critique: weak (best 0.00); rewording and trying again",
		"reworded the search (try 2): 'why was I charged twice'",
		RETRIEVE_NOTE_BILLING.replace("3 passages", "1 passages"),
		CRITIQUE_NOTE_OK,
		"drafted a grounded reply",
		POLICY_NOTE_HIGH,
	]


@patch("scoutbot.core._client")
def test_the_loop_is_bounded_and_drafts_a_decline_after_max_attempts(mock_client):
	_wire(mock_client)
	graph = build_ticket_graph(
		kb=_billing_only_kb(),
		formulate=_scripted_formulate("where is my delivery"),
	)

	final = graph.invoke(
		initial_state("I was charged twice.", "1001", "T-bound"), thread_config("T-bound")
	)

	assert len(final["tried_queries"]) == MAX_RETRIEVAL_ATTEMPTS
	assert final["retrieval_ok"] is False
	assert final["draft_reply"] == DRAFT_TEXT
	assert final["notes"].count("critique: weak (best 0.00); rewording and trying again") == (
		MAX_RETRIEVAL_ATTEMPTS - 1
	)
	give_up = f"critique: still weak after {MAX_RETRIEVAL_ATTEMPTS} tries (best 0.00); drafting a decline"
	assert give_up in final["notes"]
	assert final["notes"].index(give_up) < final["notes"].index("drafted a grounded reply")


def test_classify_query_node_records_the_route():
	for route, expected_note in [
		(QueryRoute.direct.value, "routed to a direct reply (no retrieval needed)"),
		(QueryRoute.retrieve.value, "routed to a single retrieval"),
		(QueryRoute.iterative.value, "routed to iterative retrieval"),
	]:
		seen = {}

		def spy(ticket_text, _route=route):
			seen["ticket"] = ticket_text
			return _route

		state = initial_state("Thanks, that's all!", "1001", "T-classify")

		update = classify_query_node(state, classify=spy)

		assert seen["ticket"] == "Thanks, that's all!"
		assert update["route"] == route
		assert update["notes"] == [expected_note]


def test_route_query_covers_its_three_exits():
	assert route_query({"route": QueryRoute.direct.value}) == "direct"
	assert route_query({"route": QueryRoute.retrieve.value}) == "retrieve"
	assert route_query({"route": QueryRoute.iterative.value}) == "iterative"
	assert route_query({}) == "iterative"
	assert route_query({"route": "nonsense"}) == "iterative"


def test_route_after_critique_lets_a_single_retrieval_skip_the_reword():
	weak = {"retrieval_ok": False, "tried_queries": ["a"]}
	assert route_after_critique({**weak, "route": QueryRoute.iterative.value}) == "reformulate"
	assert route_after_critique({**weak, "route": QueryRoute.retrieve.value}) == "draft_reply"


@patch("scoutbot.core._client")
def test_a_direct_ticket_skips_retrieval_entirely(mock_client):
	_wire(mock_client, LOW_TRIAGE)
	graph = build_ticket_graph(classify=lambda ticket_text: QueryRoute.direct.value)

	names = []
	for chunk in graph.stream(
		initial_state("Thanks, that's all I needed!", "1001", "T-direct"),
		thread_config("T-direct"),
		stream_mode="updates",
	):
		names.extend(chunk)
	final = graph.get_state(thread_config("T-direct")).values

	assert "formulate_query" not in names
	assert "retrieve_knowledge" not in names
	assert "critique_retrieval" not in names
	assert final["route"] == "direct"
	assert final["search_query"] == ""
	assert final["tried_queries"] == []
	assert final["retrieved"] == []
	assert "routed to a direct reply (no retrieval needed)" in final["notes"]
	assert "drafted a reply" in final["notes"]
	assert "drafted a grounded reply" not in final["notes"]


@patch("scoutbot.core._client")
def test_a_single_retrieval_ticket_searches_once_and_does_not_loop(mock_client):
	_wire(mock_client)
	graph = build_ticket_graph(
		kb=_billing_only_kb(),
		classify=lambda ticket_text: QueryRoute.retrieve.value,
		formulate=_scripted_formulate("where is my delivery", "should never be used"),
	)

	final = graph.invoke(
		initial_state("I was charged twice.", "1001", "T-single"), thread_config("T-single")
	)

	assert final["route"] == "retrieve"
	assert final["tried_queries"] == ["where is my delivery"]
	assert final["retrieval_ok"] is False
	assert "critique: weak (best 0.00); single-retrieval route, drafting anyway" in final["notes"]
	assert not any("reworded" in note for note in final["notes"])


@patch("scoutbot.core._client")
def test_the_pause_payload_carries_what_a_reviewer_needs(mock_client):
	_wire(mock_client)
	graph = build_ticket_graph()
	config = thread_config("T-payload")

	final = graph.invoke(
		initial_state("I was charged twice.", "1001", "T-payload", refund_amount=900.0), config
	)
	payload = final["__interrupt__"][0].value

	assert payload["ticket_id"] == "T-payload"
	assert payload["draft_reply"] == DRAFT_TEXT
	assert payload["approver_required"] == "billing_manager"
	assert payload["amount"] == 900.0
	assert "900.00" in payload["why"]
	assert "pro plan" in payload["account"]


@patch("scoutbot.core._client")
def test_the_resume_value_is_what_the_interrupt_call_returns(mock_client):
	_wire(mock_client)
	graph = build_ticket_graph()
	config = thread_config("T-resume")

	graph.invoke(initial_state("I was charged twice.", "1001", "T-resume"), config)
	final = graph.invoke(Command(resume={"approved": True, "by": "priya", "role": "support_lead"}), config)

	assert final["resolution"]["approved"] is True
	assert final["resolution"]["reviewed_by"] == "priya"
	assert final["notes"][-2] == "priya approved the draft"
	assert graph.get_state(config).next == ()


@patch("scoutbot.core._client")
def test_a_rejection_finishes_the_run_and_sends_nothing(mock_client):
	_wire(mock_client)
	graph = build_ticket_graph()
	config = thread_config("T-reject")

	graph.invoke(initial_state("I was charged twice.", "1001", "T-reject"), config)
	final = graph.invoke(Command(resume={"approved": False, "by": "dana", "role": "billing_manager"}), config)

	assert final["resolution"]["approved"] is False
	assert final["notes"][-1] == "nothing sent: not approved"


@patch("scoutbot.core._client")
def test_an_unauthorised_approver_cannot_approve_and_nothing_is_sent(mock_client):
	_wire(mock_client)
	graph = build_ticket_graph()
	config = thread_config("T-unauth")

	graph.invoke(
		initial_state("I want a refund.", "1001", "T-unauth", refund_amount=900.0), config
	)
	final = graph.invoke(
		Command(resume={"approved": True, "by": "priya", "role": "support_lead"}), config
	)

	assert final["resolution"]["approved"] is False
	assert final["resolution"]["authorised"] is False
	assert final["resolution"]["approver_required"] == "billing_manager"
	assert final["notes"][-2] == "priya (support_lead) may not approve this: billing_manager required"
	assert final["notes"][-1] == "nothing sent: not authorised"


@patch("scoutbot.core._client")
def test_a_billing_manager_can_approve_what_a_lead_cannot(mock_client):
	_wire(mock_client)
	graph = build_ticket_graph()
	config = thread_config("T-auth")

	graph.invoke(
		initial_state("I want a refund.", "1001", "T-auth", refund_amount=900.0), config
	)
	final = graph.invoke(
		Command(resume={"approved": True, "by": "dana", "role": "billing_manager"}), config
	)

	assert final["resolution"]["approved"] is True
	assert final["resolution"]["authorised"] is True
	assert final["notes"][-1] == "reply sent to the customer (ledger key T-auth:send_reply)"


@patch("scoutbot.core._client")
def test_a_bare_boolean_resume_value_also_works(mock_client):
	_wire(mock_client)
	graph = build_ticket_graph()
	config = thread_config("T-bare")

	graph.invoke(initial_state("I was charged twice.", "1001", "T-bare"), config)
	final = graph.invoke(Command(resume=True), config)

	assert final["resolution"]["reviewed_by"] == "unknown"
	assert final["resolution"]["authorised"] is False


@patch("scoutbot.core._client")
def test_resuming_re_runs_the_paused_node_but_not_the_finished_ones(mock_client):
	messages = _wire(mock_client)
	graph = build_ticket_graph()
	config = thread_config("T-rerun")

	graph.invoke(initial_state("I was charged twice.", "1001", "T-rerun"), config)
	assert messages.create.call_count == 1
	assert messages.stream.call_count == 1

	graph.invoke(Command(resume={"approved": True, "by": "priya", "role": "support_lead"}), config)

	assert messages.create.call_count == 1
	assert messages.stream.call_count == 1
	assert graph.get_state(config).values["notes"].count("drafted a grounded reply") == 1


@patch("scoutbot.core._client")
def test_the_pausing_node_runs_its_own_code_again_on_resume(mock_client):
	_wire(mock_client)
	entries = []
	real_escalate = graph_module.escalate_node

	def counting_escalate(state):
		entries.append(state["ticket_id"])
		return real_escalate(state)

	with patch("scoutbot.graph.escalate_node", counting_escalate):
		graph = build_ticket_graph()
		config = thread_config("T-count")
		graph.invoke(initial_state("I was charged twice.", "1001", "T-count"), config)
		assert entries == ["T-count"]

		graph.invoke(Command(resume={"approved": True, "by": "priya", "role": "support_lead"}), config)

	assert entries == ["T-count", "T-count"]


@patch("scoutbot.core._client")
def test_without_a_checkpointer_a_pause_fails_late_rather_than_loudly(mock_client):
	_wire(mock_client)
	graph = ticket_graph_builder().compile()

	final = graph.invoke(initial_state("I was charged twice.", "1001", "T-nocp"))

	assert "__interrupt__" in final
	assert final["resolution"] == {}

	with pytest.raises(RuntimeError, match="without checkpointer"):
		graph.invoke(Command(resume=True))


@patch("scoutbot.core._client")
def test_build_ticket_graph_defaults_to_an_in_memory_checkpointer(mock_client):
	_wire(mock_client)
	graph = build_ticket_graph()
	config = thread_config("T-default")

	graph.invoke(initial_state("I was charged twice.", "1001", "T-default"), config)

	assert graph.get_state(config).next == ("escalate",)


def test_send_reply_node_is_an_ordinary_function_with_its_own_ledger():
	ledger = Ledger.in_memory()
	state = initial_state("I was charged twice.", "1001", "T-plain-send")
	state["draft_reply"] = DRAFT_TEXT
	state["resolution"] = {"approved": True, "authorised": True}
	sent = []

	with patch("scoutbot.notify.print", create=True):
		update = send_reply_node(state, ledger=ledger)
	assert "reply sent to the customer" in update["notes"][0]

	again = send_reply_node(state, ledger=ledger)
	assert again["notes"] == ["reply already sent for T-plain-send, so this attempt sent nothing"]
	assert sent == []


@patch("scoutbot.core._client")
def test_a_retry_after_a_successful_send_does_not_send_twice(mock_client):
	_wire(mock_client, LOW_TRIAGE)
	ledger = Ledger.in_memory()
	transport = []
	graph = build_ticket_graph(ledger=ledger, fail_after_send=2)

	with patch("scoutbot.notify.print", create=True):
		final = graph.invoke(
			initial_state("How do I export a CSV?", "1001", "T-retry"), thread_config("T-retry")
		)

	assert final["resolution"]["approved"] is True
	assert len(ledger.entries()) == 1
	assert ledger.entries()[0][0] == "T-retry:send_reply"
	assert transport == []


@patch("scoutbot.core._client")
def test_the_same_ticket_run_twice_only_ever_sends_one_email(mock_client):
	_wire(mock_client, LOW_TRIAGE)
	ledger = Ledger.in_memory()
	graph = build_ticket_graph(ledger=ledger)

	with patch("scoutbot.notify.print", create=True):
		graph.invoke(
			initial_state("How do I export a CSV?", "1001", "T-twice"), thread_config("run-a")
		)
		second = graph.invoke(
			initial_state("How do I export a CSV?", "1001", "T-twice"), thread_config("run-b")
		)

	assert second["notes"][-1] == "reply already sent for T-twice, so this attempt sent nothing"
	assert len(ledger.entries()) == 1


@patch("scoutbot.core._client")
def test_a_file_backed_ledger_survives_into_a_second_graph(mock_client, tmp_path):
	_wire(mock_client, LOW_TRIAGE)
	db = tmp_path / "ledger.db"

	with patch("scoutbot.notify.print", create=True):
		first = build_ticket_graph(ledger=Ledger.at(db))
		first.invoke(
			initial_state("How do I export a CSV?", "1001", "T-file"), thread_config("run-1")
		)

		second = build_ticket_graph(ledger=Ledger.at(db))
		final = second.invoke(
			initial_state("How do I export a CSV?", "1001", "T-file"), thread_config("run-2")
		)

	assert final["notes"][-1] == "reply already sent for T-file, so this attempt sent nothing"
	assert len(Ledger.at(db).entries()) == 1


@patch("scoutbot.core._client")
def test_in_memory_checkpointer_keeps_the_finished_run_on_its_thread(mock_client):
	_wire(mock_client, LOW_TRIAGE)
	graph = build_ticket_graph(InMemorySaver())
	config = thread_config("T-4471")

	graph.invoke(initial_state("How do I export a CSV?", "1001", "T-4471"), config)
	snapshot = graph.get_state(config)

	assert snapshot.values["triage"] == LOW_TRIAGE
	assert snapshot.values["resolution"]["path"] == "auto_approved"
	assert snapshot.next == ()


@patch("scoutbot.core._client")
def test_get_state_names_the_node_that_still_has_to_run(mock_client, tmp_path):
	_wire(mock_client)
	config = thread_config("T-4471")

	with patch("scoutbot.graph.escalate_node", _boom):
		graph = build_ticket_graph(sqlite_checkpointer(tmp_path / "checkpoints.db"))
		with pytest.raises(RuntimeError):
			graph.invoke(
				initial_state("I was charged twice.", "1001", "T-4471"),
				config,
				durability="sync",
			)

	snapshot = graph.get_state(config)
	assert snapshot.next == ("escalate",)
	assert snapshot.values["triage"] == VALID_TRIAGE
	assert snapshot.values["resolution"] == {}


@patch("scoutbot.core._client")
def test_crash_then_resume_does_not_re_run_the_model_calls(mock_client, tmp_path):
	messages = _wire(mock_client)
	db = tmp_path / "checkpoints.db"
	config = thread_config("T-4471")
	start = initial_state("I was charged twice.", "1001", "T-4471")

	with patch("scoutbot.graph.escalate_node", _boom):
		crashed = build_ticket_graph(sqlite_checkpointer(db))
		with pytest.raises(RuntimeError):
			crashed.invoke(start, config, durability="sync")

	assert messages.create.call_count == 1
	assert messages.stream.call_count == 1

	resumed = build_ticket_graph(sqlite_checkpointer(db), ledger=Ledger.at(db))
	recovered = resumed.invoke(None, config)

	assert recovered["triage"] == VALID_TRIAGE
	assert recovered["draft_reply"] == DRAFT_TEXT
	assert "__interrupt__" in recovered
	assert messages.create.call_count == 1
	assert messages.stream.call_count == 1

	with patch("scoutbot.notify.print", create=True):
		final = resumed.invoke(Command(resume={"approved": True, "by": "priya", "role": "support_lead"}), config)
	assert final["resolution"]["path"] == "escalated"
	assert final["notes"] == [
		"looked up 1001: found",
		"triaged as billing/high",
		ROUTE_NOTE_ITERATIVE,
		QUERY_NOTE_BILLING,
		RETRIEVE_NOTE_BILLING,
		CRITIQUE_NOTE_OK,
		"drafted a grounded reply",
		POLICY_NOTE_HIGH,
		"priya approved the draft",
		"reply sent to the customer (ledger key T-4471:send_reply)",
	]


@patch("scoutbot.core._client")
def test_resuming_with_input_instead_of_a_command_re_runs_the_whole_graph(mock_client, tmp_path):
	messages = _wire(mock_client)
	db = tmp_path / "checkpoints.db"
	config = thread_config("T-4471")
	start = initial_state("I was charged twice.", "1001", "T-4471")
	graph = build_ticket_graph(sqlite_checkpointer(db))

	graph.invoke(start, config, durability="sync")
	assert graph.get_state(config).next == ("escalate",)

	graph.invoke(start, config, durability="sync")

	assert messages.create.call_count == 2
	assert messages.stream.call_count == 2
	snapshot = graph.get_state(config)
	assert snapshot.values["notes"].count("triaged as billing/high") == 2
	assert snapshot.values["resolution"] == {}
	assert snapshot.next == ("escalate",)


@patch("scoutbot.core._client")
def test_two_thread_ids_on_one_database_stay_independent(mock_client, tmp_path):
	_wire(mock_client)
	graph = build_ticket_graph(sqlite_checkpointer(tmp_path / "checkpoints.db"))

	graph.invoke(initial_state("I was charged twice.", "1001", "T-1"), thread_config("T-1"))
	other = graph.get_state(thread_config("T-2"))

	assert other.values == {}
	assert graph.get_state(thread_config("T-1")).values["ticket_id"] == "T-1"
