from pathlib import Path

from dotenv import load_dotenv

from scoutbot import build_ticket_graph, initial_state, thread_config
from scoutbot.knowledge import LOW_CONFIDENCE, KnowledgeBase, fastembed_embedder

load_dotenv()

HERE = Path(__file__).parent
CORPUS_DIR = HERE / "knowledge_base"
DB_PATH = HERE / "knowledge.db"

TICKETS = [
	("T-9201", "1001", "How long does a refund take to reach my account?"),
	("T-9202", "1002", "Do I have to pay for shipping on a thirty euro order?"),
	("T-9203", "1001", "What import duties will I owe if it ships from outside the EU?"),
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


def _run_one(graph, ticket_id: str, customer_id: str, question: str) -> None:
	print(f"=== {ticket_id}: {question} ===")
	state = initial_state(question, customer_id, ticket_id)

	draft_pieces: list[str] = []
	retrieved: list[dict] = []
	for mode, chunk in graph.stream(
		state, thread_config(ticket_id), stream_mode=["updates", "custom"]
	):
		if mode == "custom":
			draft_pieces.append(chunk["draft_chunk"])
		elif "retrieve_knowledge" in chunk:
			retrieved = chunk["retrieve_knowledge"]["retrieved"]

	best = retrieved[0]["score"] if retrieved else 0.0
	flag = "  <- low confidence, expect a refusal" if best < LOW_CONFIDENCE else ""
	print("  retrieved:")
	for passage in retrieved:
		snippet = passage["text"]
		snippet = snippet if len(snippet) <= 70 else snippet[:67] + "..."
		print(f"    [{passage['source']}] {passage['score']:.2f}  {snippet}")
	print(f"  best score: {best:.2f}{flag}")
	print(f"  grounded reply: {''.join(draft_pieces).strip()}\n")


def main() -> None:
	kb = _build_or_open_kb()
	graph = build_ticket_graph(kb=kb)
	for ticket_id, customer_id, question in TICKETS:
		_run_one(graph, ticket_id, customer_id, question)
	kb.close()


if __name__ == "__main__":
	main()
