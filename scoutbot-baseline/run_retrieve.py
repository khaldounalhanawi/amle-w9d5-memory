from pathlib import Path

from scoutbot.knowledge import KnowledgeBase, fastembed_embedder

HERE = Path(__file__).parent
CORPUS_DIR = HERE / "knowledge_base"
DB_PATH = HERE / "knowledge.db"

QUESTIONS = [
	"How long does a refund take to reach my account?",
	"Do I pay for shipping on a 30 euro order?",
	"My headphones stopped charging after six months, are they covered?",
	"Why was I charged twice for one order?",
	"What is the capital of France?",
]


def _build_or_open() -> KnowledgeBase:
	embed = fastembed_embedder()
	if DB_PATH.exists():
		kb = KnowledgeBase(embed, db_path=DB_PATH)
		if kb.count() > 0:
			print(f"Opened existing knowledge base: {kb.count()} chunks in {DB_PATH.name}\n")
			return kb
		kb.close()
		DB_PATH.unlink()
	print("Building knowledge base (first run downloads the model, then caches it)...")
	kb = KnowledgeBase.build(CORPUS_DIR, embed, db_path=DB_PATH)
	print(f"Indexed {kb.count()} chunks from {CORPUS_DIR.name}/ into {DB_PATH.name}\n")
	return kb


def main() -> None:
	kb = _build_or_open()
	for question in QUESTIONS:
		print(f"Q: {question}")
		hits = kb.search(question, k=2)
		for rank, hit in enumerate(hits, start=1):
			snippet = hit.text if len(hit.text) <= 90 else hit.text[:87] + "..."
			print(f"   {rank}. [{hit.source} #{hit.ordinal}] score={hit.score:.3f}  {snippet}")
		best = hits[0].score if hits else 0.0
		if best < 0.5:
			print("   (top score is low - the corpus probably does not answer this)")
		print()
	kb.close()


if __name__ == "__main__":
	main()
