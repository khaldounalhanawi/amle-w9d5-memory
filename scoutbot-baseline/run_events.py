import json
import sys
from pathlib import Path

from dotenv import load_dotenv
from langgraph.types import Command

from scoutbot import build_ticket_graph, initial_state, sqlite_checkpointer, thread_config

load_dotenv()

DB_PATH = Path(__file__).parent / "checkpoints.db"

TICKET_ID = "T-4471"
TICKET_TEXT = (
	"I was charged twice for my annual plan and I want one of the charges refunded today."
)
CUSTOMER_ID = "1001"

REVIEWER = "priya"


def _graph():
	return build_ticket_graph(sqlite_checkpointer(DB_PATH))


def _reset_database() -> None:
	for path in (DB_PATH, Path(f"{DB_PATH}-wal"), Path(f"{DB_PATH}-shm")):
		path.unlink(missing_ok=True)


def start_phase() -> None:
	_reset_database()
	graph = _graph()
	config = thread_config(TICKET_ID)

	print(f"=== {TICKET_ID}: {TICKET_TEXT[:60]}... ===\n")
	drafting = False
	for mode, chunk in graph.stream(
		initial_state(TICKET_TEXT, CUSTOMER_ID, TICKET_ID),
		config,
		stream_mode=["updates", "custom"],
	):
		if mode == "custom":
			if not drafting:
				print("  draft, as it is written:\n")
				print("      ", end="", flush=True)
				drafting = True
			print(chunk["draft_chunk"], end="", flush=True)
			continue

		for node_name, update in chunk.items():
			if drafting:
				print("\n")
				drafting = False
			if node_name == "__interrupt__":
				payload = update[0].value
				print("  the run STOPPED and is waiting for a person:\n")
				print(f"      question: {payload['question']}")
				print(f"      why:      {payload['why']}")
				print(f"      account:  {payload['account']}")
				continue
			print(f"  node {node_name!r} finished: {json.dumps(update.get('notes', []))}")

	snapshot = graph.get_state(config)
	print(f"\n  next node still owed: {snapshot.next}")
	print("  this process is about to exit. The ticket is not lost, and nothing is blocked.")
	print("  answer it with: python run_events.py --approve")


def resume_phase(approved: bool) -> None:
	graph = _graph()
	config = thread_config(TICKET_ID)

	snapshot = graph.get_state(config)
	if not snapshot.next:
		print("Nothing is waiting on this thread. Run `python run_events.py` first.")
		return

	print(f"=== {TICKET_ID}, resumed in a new process ===\n")
	print(f"  waiting at:      {snapshot.next}")
	print(f"  drafted earlier: {snapshot.values['draft_reply'][:60]}...")
	print(f"  triaged earlier: {json.dumps(snapshot.values['triage'])}\n")
	print(f"  {REVIEWER} says: {'approve' if approved else 'reject'}\n")

	for mode, chunk in graph.stream(
		Command(resume={"approved": approved, "by": REVIEWER, "role": "support_lead"}),
		config,
		stream_mode=["updates", "custom"],
	):
		if mode == "custom":
			print(f"  unexpected custom event: {chunk}")
			continue
		for node_name, update in chunk.items():
			print(f"  node {node_name!r} finished: {json.dumps(update.get('notes', []))}")

	final = graph.get_state(config)
	print(f"\n  resolution: {json.dumps(final.values['resolution'])}")
	print(f"  notes:      {json.dumps(final.values['notes'])}")
	print("  no model call in this process: both the triage and the draft came off disk.")


def wrong_resume_phase() -> None:
	graph = _graph()
	config = thread_config(TICKET_ID)

	before = graph.get_state(config)
	if not before.next:
		print("Nothing is waiting on this thread. Run `python run_events.py` first.")
		return

	print(f"  waiting at:     {before.next}")
	print(f"  notes so far:   {len(before.values['notes'])}")
	print("  resuming with the initial state instead of Command(resume=...):\n")
	graph.invoke(initial_state(TICKET_TEXT, CUSTOMER_ID, TICKET_ID), config)

	after = graph.get_state(config)
	print(f"      resolution:    {json.dumps(after.values['resolution'])}")
	print(f"      still waiting: {after.next}")
	print(f"      notes now:     {len(after.values['notes'])}")
	for note in after.values["notes"]:
		print(f"          {note}")
	print("\n  No exception, and no progress. Passing input restarts the graph from the top on")
	print("  top of the state that was already there, so every note is duplicated and both")
	print("  model calls were paid for again. Then it reached the same pause and stopped again.")


def main() -> None:
	flags = set(sys.argv[1:])
	if "--approve" in flags:
		resume_phase(approved=True)
	elif "--reject" in flags:
		resume_phase(approved=False)
	elif "--wrong-resume" in flags:
		wrong_resume_phase()
	else:
		start_phase()


if __name__ == "__main__":
	main()
