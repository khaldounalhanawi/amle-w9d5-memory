import json
import sys
from pathlib import Path

from dotenv import load_dotenv
from langgraph.types import Command

from scoutbot import (
	Ledger,
	build_ticket_graph,
	initial_state,
	reset_flaky_counter,
	sqlite_checkpointer,
	thread_config,
)

load_dotenv()

DB_PATH = Path(__file__).parent / "checkpoints.db"

TICKET_ID = "T-4471"
TICKET_TEXT = (
	"I was charged twice for my annual plan and I want one of the charges refunded today."
)
CUSTOMER_ID = "1001"
REFUND_AMOUNT = 900.0

DANA = {"by": "dana", "role": "billing_manager"}
PRIYA = {"by": "priya", "role": "support_lead"}


def _graph(fail_after_send: int = 0):
	return build_ticket_graph(
		checkpointer=sqlite_checkpointer(DB_PATH),
		ledger=Ledger.at(DB_PATH),
		fail_after_send=fail_after_send,
	)


def _reset_database() -> None:
	for path in (DB_PATH, Path(f"{DB_PATH}-wal"), Path(f"{DB_PATH}-shm")):
		path.unlink(missing_ok=True)
	reset_flaky_counter()


def _print_notes(node_name: str, update: dict) -> None:
	for note in update.get("notes", []):
		print(f"  {node_name}: {note}")


def start_phase() -> None:
	_reset_database()
	graph = _graph()
	config = thread_config(TICKET_ID)

	print(f"=== {TICKET_ID}: EUR {REFUND_AMOUNT:.2f} refund request ===\n")
	for mode, chunk in graph.stream(
		initial_state(TICKET_TEXT, CUSTOMER_ID, TICKET_ID, refund_amount=REFUND_AMOUNT),
		config,
		stream_mode=["updates", "custom"],
	):
		if mode == "custom":
			continue
		for node_name, update in chunk.items():
			if node_name == "__interrupt__":
				payload = update[0].value
				print("\n  the run STOPPED, and it knows who it is waiting for:\n")
				print(f"      question:  {payload['question']}")
				print(f"      requires:  {payload['approver_required']}")
				print(f"      because:   {payload['why']}")
				print(f"      amount:    EUR {payload['amount']:.2f}")
				print(f"      account:   {payload['account']}")
				continue
			_print_notes(node_name, update)

	snapshot = graph.get_state(config)
	print(f"\n  next node still owed: {snapshot.next}")
	print("  nothing has been sent to the customer yet.")
	print("  a billing manager can finish it:  python run_approval.py --approve")
	print("  or watch a support lead try:       python run_approval.py --approve-wrong-role")
	print("  (a refused run ends refused, so re-run this command before --approve)")


def resume_phase(reviewer: dict, fail_after_send: int = 0) -> None:
	graph = _graph(fail_after_send=fail_after_send)
	config = thread_config(TICKET_ID)

	snapshot = graph.get_state(config)
	if not snapshot.next:
		print("Nothing is waiting on this thread. Run `python run_approval.py` first.")
		return

	required = snapshot.values["approval"]["approver"]
	print(f"=== {TICKET_ID}, resumed in a new process ===\n")
	print(f"  waiting at:  {snapshot.next}")
	print(f"  policy says: {required} must approve ({snapshot.values['approval']['reason']})")
	print(f"  answering as: {reviewer['by']}, a {reviewer['role']}\n")
	if fail_after_send:
		print(f"  the mail gateway will drop the connection {fail_after_send}x AFTER accepting\n")

	for mode, chunk in graph.stream(
		Command(resume={"approved": True, **reviewer}),
		config,
		stream_mode=["updates", "custom"],
	):
		if mode == "custom":
			continue
		for node_name, update in chunk.items():
			_print_notes(node_name, update)

	final = graph.get_state(config)
	print(f"\n  resolution: {json.dumps(final.values['resolution'])}")
	_print_ledger()


def _print_ledger() -> None:
	rows = Ledger.at(DB_PATH).entries()
	print("\n  side_effects table:")
	if not rows:
		print("      (empty: nothing was sent)")
	for key, detail, created_at in rows:
		print(f"      {key}  |  {detail}  |  {created_at}")
	print(f"      {len(rows)} row(s), so the customer received {len(rows)} email(s).")


def flaky_phase() -> None:
	_reset_database()
	print("--- phase 1: run until the approver is needed ---\n")
	graph = _graph()
	config = thread_config(TICKET_ID)
	graph.invoke(
		initial_state(TICKET_TEXT, CUSTOMER_ID, TICKET_ID, refund_amount=REFUND_AMOUNT),
		config,
	)
	snapshot = graph.get_state(config)
	print(f"  stopped at {snapshot.next}, needing {snapshot.values['approval']['approver']}")

	print("\n--- phase 2: the right person approves, and the gateway misbehaves ---\n")
	resume_phase(DANA, fail_after_send=2)
	print("\n  three attempts at send_reply, one email. The two retries found the ledger row")
	print("  their own first attempt had written, and did not send again.")


def main() -> None:
	flags = set(sys.argv[1:])
	if "--approve" in flags:
		resume_phase(DANA)
	elif "--approve-wrong-role" in flags:
		resume_phase(PRIYA)
	elif "--flaky" in flags:
		flaky_phase()
	else:
		start_phase()


if __name__ == "__main__":
	main()
