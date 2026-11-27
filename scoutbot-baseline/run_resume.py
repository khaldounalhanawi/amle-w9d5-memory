import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

import scoutbot.graph as graph_module
from scoutbot import build_ticket_graph, initial_state, sqlite_checkpointer, thread_config

load_dotenv()

DB_PATH = Path(__file__).parent / "checkpoints.db"

TICKET_ID = "T-4471"
TICKET_TEXT = (
	"I was charged twice for my annual plan and I want one of the charges refunded today."
)
CUSTOMER_ID = "1001"

WATCHED_FIELDS = ("triage", "approval", "resolution", "notes")


def _the_box_restarts(state):
	print("\n  *** the box restarts. no cleanup, no goodbye. ***")
	print(f"  now run: python {Path(__file__).name}")
	sys.stdout.flush()
	os._exit(1)


def _graph():
	return build_ticket_graph(sqlite_checkpointer(DB_PATH))


def _reset_database() -> None:
	for suffix in ("", "-wal", "-shm"):
		Path(str(DB_PATH) + suffix).unlink(missing_ok=True)


def _print_fields(indent: str, data: dict) -> None:
	for field in WATCHED_FIELDS:
		if data.get(field):
			print(f"{indent}{field}: {json.dumps(data[field])}")


def crash_phase() -> None:
	_reset_database()
	graph_module.escalate_node = _the_box_restarts

	print(f"FRIDAY 4:50pm  ticket {TICKET_ID}, checkpoints -> {DB_PATH.name}")
	graph = _graph()

	for chunk in graph.stream(
		initial_state(TICKET_TEXT, CUSTOMER_ID, TICKET_ID),
		thread_config(TICKET_ID),
		stream_mode="updates",
		durability="sync",
	):
		for node_name, update in chunk.items():
			print(f"  ran {node_name!r}, which wrote:")
			_print_fields("      ", update)


def resume_phase() -> None:
	if not DB_PATH.exists():
		print(f"No {DB_PATH.name} yet. Run: python {Path(__file__).name} --crash")
		return

	graph = _graph()
	config = thread_config(TICKET_ID)
	snapshot = graph.get_state(config)

	print(f"SATURDAY 9am   new process, nothing in memory, thread_id={TICKET_ID!r}")
	print("  what was on disk:")
	_print_fields("      ", snapshot.values)
	print(f"  what still has to run: {snapshot.next or '(nothing, this run finished)'}")

	if not snapshot.next:
		return

	print("\n  resuming with stream(None, config), which means 'use what is on the thread'...")
	for chunk in graph.stream(None, config, stream_mode="updates", durability="sync"):
		for node_name, update in chunk.items():
			print(f"  ran {node_name!r}, which wrote:")
			_print_fields("      ", update)

	print("\n  final state:")
	_print_fields("      ", graph.get_state(config).values)
	print("\n  note which node did NOT run just now: 'triage_ticket'. It completed on Friday, so")
	print("  its result came off disk and the model was not called a second time.")


def main() -> None:
	if "--crash" in sys.argv:
		crash_phase()
	else:
		resume_phase()


if __name__ == "__main__":
	main()
