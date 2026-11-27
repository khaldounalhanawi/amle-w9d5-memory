import json
from pathlib import Path

from dotenv import load_dotenv

from scoutbot import build_ticket_graph, initial_state, thread_config

load_dotenv()

TICKETS_PATH = Path(__file__).parent / "sample_tickets.json"
WATCHED_FIELDS = ("customer", "triage", "draft_reply", "approval", "resolution", "notes")


def _print_fields(indent: str, data: dict, fields=WATCHED_FIELDS) -> None:
	for field in fields:
		if field not in data:
			continue
		rendered = json.dumps(data[field])
		print(f"{indent}{field}: {rendered}")


def main():
	graph = build_ticket_graph()
	tickets = json.loads(TICKETS_PATH.read_text())

	for ticket in tickets[:1]:
		print(f"=== {ticket['id']}: EUR {ticket['refund_amount']:.2f} | "
			  f"{ticket['text'][:45]}... ===")
		state = initial_state(
			ticket["text"],
			ticket["customer_id"],
			ticket["id"],
			refund_amount=ticket["refund_amount"],
		)

		first_snapshot = True
		for mode, chunk in graph.stream(
			state, thread_config(ticket["id"]), stream_mode=["updates", "values"]
		):
			if mode == "updates":
				for node_name, update in chunk.items():
					if node_name == "__interrupt__":
						required = update[0].value.get("approver_required", "a human")
						print(f"  the run stopped, waiting for: {required}. "
							  "See run_approval.py.")
						continue
					print(f"  node {node_name!r} returned:")
					_print_fields("      ", update)
			else:
				# print(f"  {'starting state:' if first_snapshot else 'state is now:'}")
				# _print_fields("      ", chunk)
				first_snapshot = False
			print ("=="*22)
		print()


if __name__ == "__main__":
	main()
