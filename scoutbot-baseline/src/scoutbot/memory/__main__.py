from .memory_store import MemoryStore
from .sqlite_backend import SqliteBackend
from fastembed import TextEmbedding

def main():
	model = TextEmbedding()

	def embedder(text: str) -> list[float]:
		return next(iter(model.embed([text]))).tolist()
# 
	store = MemoryStore(embedder= embedder, backend= SqliteBackend('yoko.db'))

	# store.write(customer_id='01', ticket_id='t02',text='your name is falafel')
	# store.write(customer_id='01', ticket_id='t03',text='you like movies, especialy pulp fiction')


	mem = store.recall(customer_id='01',query='wie heissen sie?', min_score=.4,k=1)
	print (mem)


if __name__ == "__main__":
	main()
