from pathlib import Path

from dotenv import load_dotenv

from scoutbot import build_ticket_graph, initial_state, thread_config
from scoutbot.knowledge import (
	LOW_CONFIDENCE,
	MAX_RETRIEVAL_ATTEMPTS,
	KnowledgeBase,
	fastembed_embedder,
)

load_dotenv()

HERE = Path(__file__).parent
CORPUS_DIR = HERE / "knowledge_base"
DB_PATH = HERE / "knowledge.db"

TICKETS = [
	("T-9401", "1001", "Thanks so much, that's everything I needed - you can close this one!"),
	("T-9402", "1001", "How long do refunds usually take to come through?"),
	("T-9403", "1001", "This is the third time I've asked - where is the money you owe me back?"),
]


def _build_or_open_kb() -> KnowledgeBase:
	embed = fastembed_embedder()
	if DB_PATH.exists():
		kb = KnowledgeBase(embed, db_path=DB_PATH)
		if kb.count() > 0:
			print(f"Opened knowledge base: {kb.count()} chunks in {DB_PATH.name}\n")
			return kb
		kb.close()
		DB_PATH.unlink()
	print("Building knowledge base (first run downloads the model, then caches it)...")
	kb = KnowledgeBase.build(CORPUS_DIR, embed, db_path=DB_PATH)
	print(f"Indexed {kb.count()} chunks from {CORPUS_DIR.name}/ into {DB_PATH.name}\n")
	return kb


_ROUTE_BLURB = {
	"direct": "direct (no retrieval)",
	"retrieve": "single retrieval (one search)",
	"iterative": "iterative (search, judge, reword)",
}


def _run_one(graph, ticket_id: str, customer_id: str, question: str) -> None:
	print(f"=== {ticket_id}: {question} ===")
	state = initial_state(question, customer_id, ticket_id)

	draft_pieces: list[str] = []
	route = ""
	query = ""
	best = 0.0
	attempts: list[tuple[str, float, bool]] = []
	for mode, chunk in graph.stream(
		state, thread_config(ticket_id), stream_mode=["updates", "custom"]
	):
		if mode == "custom":
			draft_pieces.append(chunk["draft_chunk"])
		elif "classify_query" in chunk:
			route = chunk["classify_query"]["route"]
		elif "formulate_query" in chunk:
			query = chunk["formulate_query"]["search_query"]
		elif "retrieve_knowledge" in chunk:
			hits = chunk["retrieve_knowledge"]["retrieved"]
			best = hits[0]["score"] if hits else 0.0
		elif "critique_retrieval" in chunk:
			attempts.append((query, best, chunk["critique_retrieval"]["retrieval_ok"]))

	print(f"  route: {_ROUTE_BLURB.get(route, route)}")
	if not attempts:
		print("  retrieval: skipped - answered from courtesy, no search")
	else:
		print("  retrieval loop:")
		for i, (q, score, ok) in enumerate(attempts, start=1):
			if ok:
				verdict = "accepted"
			elif route == "retrieve":
				verdict = f"weak (< {LOW_CONFIDENCE}), but single-retrieval route drafts anyway"
			elif i >= MAX_RETRIEVAL_ATTEMPTS:
				verdict = f"still weak, out of tries (limit {MAX_RETRIEVAL_ATTEMPTS})"
			else:
				verdict = f"weak (< {LOW_CONFIDENCE}), rewording"
			print(f"    try {i}: {q!r} -> best {score:.2f} -> {verdict}")
	print(f"  reply: {''.join(draft_pieces).strip()}\n")


def main() -> None:
	kb = _build_or_open_kb()
	graph = build_ticket_graph(kb=kb)
	for ticket_id, customer_id, question in TICKETS:
		_run_one(graph, ticket_id, customer_id, question)
	kb.close()


if __name__ == "__main__":
	main()
