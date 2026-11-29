from pydantic import BaseModel
from typing import Callable
from datetime import datetime, timezone
from abc import ABC, abstractmethod


# One text in, one vector out. The caller must supply an embedder with this shape.
Embedder = Callable[[str], list[float]]


class MemoryEntryTemplate(BaseModel):
	''' What each memory consists of as saved in the database '''
	customer_id:	str
	ticket_id:		str
	text:			str
	vector:			list[float]
	time_stamp:		datetime


# ----------------- Interface ----------------- #

class MemoryBackend(ABC):
	''' Template for memory back end '''

	@abstractmethod
	def create_table(self) -> None:
		'''Create the storage structure if it does not exist'''

	@abstractmethod
	def upsert(self, entry: MemoryEntryTemplate) -> None:
		''' Insert an entry, or overwrite it if (customer_id, ticket_id) exists '''

	@abstractmethod
	def cosine_similarity_search(self,
								 customer_id:	str,
								 query_vec:		list[float],
								 k:				int,
								 ) ->			list[tuple[float, MemoryEntryTemplate]]:
		''' CONTRACT:
			- return up to k (score, entry) pairs for this customer, best first
			- score is cosine similarity in [-1, 1]; convert if your database 
				uses distance or another scale '''

# ----------------- Class ----------------- #

class MemoryStore():
	''' The actual memory object, creates a table if not found '''
	def __init__(self, embedder: Embedder, backend: MemoryBackend):
		self.embedder = embedder
		self.backend = backend
		self.backend.create_table()

	# --- Methods --- #

	def write(self, customer_id: str, ticket_id: str, text: str):
		''' writes a memory into the database'''
		new_entry = MemoryEntryTemplate (
			customer_id =	customer_id,
			ticket_id =		ticket_id,
			text =			text,
			vector =		self.embedder (text),
			time_stamp =	datetime.now (timezone.utc),
			)

		self.backend.upsert (new_entry)

	def recall( self,
				customer_id:	str,
				query:			str,
				min_score:		float = 0.5,
				k:				int = 3,
				) ->			list[str]:
		''' returns K amount of memories that are higher than score'''
		result: list[str] = []
	
		query_vec = self.embedder (query)
		found = self.backend.cosine_similarity_search (
								customer_id =	customer_id,
								query_vec =		query_vec,
								k =				k
								)
		for score, memory in found:
			if score >= min_score:
				result.append (memory.text)

		return result
