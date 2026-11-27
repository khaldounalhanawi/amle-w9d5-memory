import json
import subprocess
import sys

PROGRAM = '''
import json, sys
from types import SimpleNamespace
from unittest.mock import patch

from langgraph.types import Command

import numpy as np

import scoutbot.graph as graph_module
import scoutbot.nodes as nodes_module
from scoutbot.graph import (
    build_ticket_graph, initial_state, sqlite_checkpointer, thread_config,
)
from scoutbot.knowledge import Chunk, KnowledgeBase
from scoutbot.notify import Ledger

db_path, phase, durability = sys.argv[1], sys.argv[2], sys.argv[3]
TRIAGE = {"category": "billing", "priority": "high", "suggested_owner": "billing-team"}
RESPONSE = SimpleNamespace(
    content=[SimpleNamespace(type="tool_use", name="triage_ticket", input=TRIAGE)]
)

# Inject an offline knowledge base, exactly as the in-process tests do: Day 2 retrieves on every
# ticket, and a child process must not download a real embedding model to run this durability test.
# "I was charged twice." matches the billing axis, so it retrieves the billing passage at score 1.0.
_AXES = ["refund", "shipping", "warranty", "billing"]
_AXIS_WORDS = {
    "refund": ("refund", "refunds"), "shipping": ("shipping", "ship"),
    "warranty": ("warranty", "defect"), "billing": ("billing", "charged", "charge", "twice"),
}


def keyword_embedder(texts):
    out = []
    for t in texts:
        low = t.lower()
        v = np.array([1.0 if any(w in low for w in _AXIS_WORDS[a]) else 0.0 for a in _AXES],
                     dtype=np.float32)
        out.append(v if v.any() else np.ones(len(_AXES), dtype=np.float32))
    return out


def fake_kb():
    kb = KnowledgeBase(keyword_embedder)
    kb.index([
        Chunk("refunds", 0, "refunds are issued within five business days"),
        Chunk("shipping", 0, "shipping is free over fifty euros"),
        Chunk("warranty", 0, "the warranty covers manufacturing defects"),
        Chunk("billing", 0, "a duplicate charge is reversed within two days"),
    ])
    return kb


nodes_module._PROCESS_KB = fake_kb()


def echo_formulate(ticket_text, tried_queries=(), weak_passages=""):
    # Day 3 runs formulate_query on every ticket, and the real one is a model call. Echo the ticket so
    # retrieval searches what the billing axis matches, keeping the child fully offline.
    return ticket_text


nodes_module.formulate_query = echo_formulate


def route_iterative(ticket_text):
    # Day 4 routes every ticket through a model call; force the full loop so this durability test runs
    # the same path Day 3 did, without spending a real classify call.
    return "iterative"


nodes_module.classify_query = route_iterative


class FakeStream:
    """`client.messages.stream(...)`: a context manager exposing `.text_stream`."""
    def __enter__(self):
        return SimpleNamespace(text_stream=iter(["Looking ", "into it."]))
    def __exit__(self, *exc_info):
        return False


def die_hard(state):
    """No exception, no cleanup: the box simply stops existing."""
    import os
    os._exit(9)


with patch("scoutbot.core._client") as mock_client:
    mock_client.return_value.messages.create.return_value = RESPONSE
    mock_client.return_value.messages.stream.return_value = FakeStream()
    config = thread_config("T-4471")

    # The ledger lives in the same file as the checkpoints, so one path is the whole record of a
    # run: where it got to, and what it has already done to the outside world.
    ledger = Ledger.at(db_path)

    if phase == "crash":
        graph_module.escalate_node = die_hard
        graph = build_ticket_graph(sqlite_checkpointer(db_path), ledger=ledger)
        graph.invoke(
            initial_state("I was charged twice.", "1001", "T-4471"),
            config,
            durability=durability,
        )
    elif phase == "send_again":
        # A brand new run of the same ticket, on its own thread, in its own process, approved all
        # over again by the same person. Nothing about this run knows the earlier one happened -
        # except the ledger. This is the shape of the real accident: a ticket re-opened, re-queued,
        # or simply run twice by a retry somewhere above the graph entirely.
        graph = build_ticket_graph(sqlite_checkpointer(db_path), ledger=ledger)
        again = thread_config("T-4471-again")
        graph.invoke(
            initial_state("I was charged twice.", "1001", "T-4471"), again, durability=durability
        )
        final = graph.invoke(
            Command(resume={"approved": True, "by": "priya", "role": "support_lead"}),
            again,
            durability=durability,
        )
        print(json.dumps({
            "notes": final.get("notes", []),
            "ledger_rows": len(ledger.entries()),
        }))
    else:
        graph = build_ticket_graph(sqlite_checkpointer(db_path), ledger=ledger)
        snapshot = graph.get_state(config)
        if not snapshot.next:
            # Nothing pending means there is nothing to resume, so don't pretend otherwise.
            final = {}
        elif phase == "resume":
            # `None` continues an unfinished run. It is not an answer to anything.
            final = graph.invoke(None, config, durability=durability)
        else:
            # A person, in a process of their own, days later as far as the run knows.
            final = graph.invoke(
                Command(resume={"approved": True, "by": "priya", "role": "support_lead"}),
                config,
                durability=durability,
            )
        print(json.dumps({
            "pending_at_startup": list(snapshot.next),
            "paused_again": "__interrupt__" in final,
            "notes": final.get("notes", []),
            "resolution": final.get("resolution", {}),
            "draft_reply": final.get("draft_reply", ""),
            "ledger_rows": len(ledger.entries()),
            "model_calls_in_this_process": (
                mock_client.return_value.messages.create.call_count
                + mock_client.return_value.messages.stream.call_count
            ),
        }))
'''


def _run_phase(db_path, phase, durability="sync"):
	return subprocess.run(
		[sys.executable, "-c", PROGRAM, str(db_path), phase, durability],
		capture_output=True,
		text=True,
	)


def _result(completed):
	assert completed.returncode == 0, completed.stderr
	return json.loads(completed.stdout.strip().splitlines()[-1])


def test_a_run_survives_the_process_being_killed(tmp_path):
	db_path = tmp_path / "checkpoints.db"

	crashed = _run_phase(db_path, "crash")
	assert crashed.returncode == 9, crashed.stderr

	result = _result(_run_phase(db_path, "resume"))

	assert result["pending_at_startup"] == ["escalate"]
	assert result["paused_again"] is True
	assert result["resolution"] == {}
	assert result["draft_reply"] == "Looking into it."
	assert result["model_calls_in_this_process"] == 0


def test_a_third_process_answers_the_question_and_the_run_finishes(tmp_path):
	db_path = tmp_path / "checkpoints.db"

	assert _run_phase(db_path, "crash").returncode == 9
	assert _run_phase(db_path, "resume").returncode == 0

	result = _result(_run_phase(db_path, "answer"))

	assert result["pending_at_startup"] == ["escalate"]
	assert result["paused_again"] is False
	assert result["resolution"]["path"] == "escalated"
	assert result["resolution"]["approved"] is True
	assert result["resolution"]["reviewed_by"] == "priya"
	assert result["notes"] == [
		"looked up 1001: found",
		"triaged as billing/high",
		"routed to iterative retrieval",
		"search query: 'I was charged twice.'",
		"retrieved 3 passages (best [billing] at 1.00)",
		"critique: retrieval is sufficient (best 1.00)",
		"drafted a grounded reply",
		"policy: needs support_lead (triaged high priority, so a person should see it)",
		"priya approved the draft",
		"reply sent to the customer (ledger key T-4471:send_reply)",
	]
	assert result["model_calls_in_this_process"] == 0
	assert result["ledger_rows"] == 1


def test_the_ledger_refuses_a_duplicate_from_a_completely_separate_process(tmp_path):
	db_path = tmp_path / "checkpoints.db"

	assert _run_phase(db_path, "crash").returncode == 9
	assert _run_phase(db_path, "resume").returncode == 0
	assert _result(_run_phase(db_path, "answer"))["ledger_rows"] == 1

	result = _result(_run_phase(db_path, "send_again"))

	assert result["notes"][-1] == "reply already sent for T-4471, so this attempt sent nothing"
	assert result["ledger_rows"] == 1


def test_durability_exit_saves_nothing_when_the_process_is_killed(tmp_path):
	db_path = tmp_path / "checkpoints.db"

	crashed = _run_phase(db_path, "crash", durability="exit")
	assert crashed.returncode == 9, crashed.stderr

	result = _result(_run_phase(db_path, "resume"))

	assert result["pending_at_startup"] == []
	assert result["notes"] == []
