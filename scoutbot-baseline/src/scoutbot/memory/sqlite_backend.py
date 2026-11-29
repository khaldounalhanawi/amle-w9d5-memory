import sqlite3
from datetime import datetime
import numpy as np

from .memory_store import MemoryBackend, MemoryEntryTemplate
from scoutbot.vectors import cosine_scores, from_blob, to_blob

sqlite_entry = {
	'create_table':
	"""
		CREATE TABLE IF NOT EXISTS memories (
			customer_id TEXT,
			ticket_id TEXT,
			text TEXT,
			vec BLOB,
			ts TEXT,
			UNIQUE(customer_id, ticket_id)
		)
	""",
	'upsert':
	"""
		INSERT INTO memories (customer_id, ticket_id, text, vec, ts)
		VALUES (?, ?, ?, ?, ?)
		ON CONFLICT(customer_id, ticket_id) DO UPDATE SET
			text = excluded.text,
			vec  = excluded.vec,
			ts   = excluded.ts
	""",
	'fetch_by_customer':
	"""
		SELECT customer_id, ticket_id, text, vec, ts FROM memories WHERE customer_id = ?
	""",
}

class SqliteBackend(MemoryBackend):

	def __init__(self, path: str = 'memory.db'):
		self.connection = sqlite3.connect(path, check_same_thread= False)
		self.connection.row_factory = sqlite3.Row

	def create_table(self) -> None:
		'''Create the storage structure if it does not exist'''
		self.connection.execute(sqlite_entry['create_table'])
		self.connection.commit()
		print ('table')


	def upsert(self, entry: MemoryEntryTemplate) -> None:
		''' Insert an entry, or overwrite it if (customer_id, ticket_id) exists '''
		self.connection.execute(sqlite_entry['upsert'], (
			entry.customer_id,
			entry.ticket_id,
			entry.text,
			to_blob(entry.vector),
			entry.time_stamp.isoformat(),
		))
		self.connection.commit()

	def cosine_similarity_search(self,
								 customer_id:	str,
								 query_vec:		list[float],
								 k:				int,
								 ) ->			list[tuple[float, MemoryEntryTemplate]]:
		result = []
		rows = self.connection.execute(
					sqlite_entry['fetch_by_customer'],
					(customer_id,),
					).fetchall()
		if not rows:
			return result

		db_matrix = np.stack([from_blob(row['vec']) for row in rows])
		query_as_array = np.asarray(query_vec, dtype=np.float32)
		scores = cosine_scores (db_matrix, query_as_array)

		indices_sorted = np.argsort (-scores)[:k]

		for index in indices_sorted:
			row = rows[index]
			entry = MemoryEntryTemplate(
				customer_id =	row['customer_id'],
				ticket_id =		row['ticket_id'],
				text =			row['text'],
				vector =		from_blob(row['vec']).tolist(),
				time_stamp =	datetime.fromisoformat(row['ts']),
				)
			result.append ((float(scores[index]), entry))

		return result
