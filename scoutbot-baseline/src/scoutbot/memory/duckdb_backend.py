import duckdb

from .memory_store import MemoryBackend, MemoryEntryTemplate

duckdb_entry = {
	'create_table':
	"""
		CREATE TABLE IF NOT EXISTS memories (
			customer_id TEXT,
			ticket_id TEXT,
			text TEXT,
			vec FLOAT[],
			ts TIMESTAMPTZ,
			PRIMARY KEY (customer_id, ticket_id)
		)
	""",
	'upsert':
	"""
		INSERT INTO memories (customer_id, ticket_id, text, vec, ts)
		VALUES (?, ?, ?, ?, ?)
		ON CONFLICT (customer_id, ticket_id) DO UPDATE SET
			text = excluded.text,
			vec  = excluded.vec,
			ts   = excluded.ts
	""",
	# Cosine similarity is computed inside DuckDB. A zero vector yields NaN/NULL,
	# which is mapped to 0 so it never outranks a real match.
	'search':
	"""
		WITH scored AS (
			SELECT customer_id, ticket_id, text, vec, ts,
				list_cosine_similarity(vec, ?::FLOAT[]) AS raw_score
			FROM memories
			WHERE customer_id = ?
		)
		SELECT customer_id, ticket_id, text, vec, ts,
			CASE WHEN raw_score IS NULL OR isnan(raw_score) THEN 0.0
				 ELSE raw_score END AS score
		FROM scored
		ORDER BY score DESC
		LIMIT ?
	""",
}

class DuckdbBackend(MemoryBackend):

	def __init__(self, path: str = 'memory.duckdb'):
		self.connection = duckdb.connect(path)

	def create_table(self) -> None:
		'''Create the storage structure if it does not exist'''
		self.connection.execute(duckdb_entry['create_table'])


	def upsert(self, entry: MemoryEntryTemplate) -> None:
		''' Insert an entry, or overwrite it if (customer_id, ticket_id) exists '''
		self.connection.execute(duckdb_entry['upsert'], (
			entry.customer_id,
			entry.ticket_id,
			entry.text,
			entry.vector,
			entry.time_stamp,
		))

	def cosine_similarity_search(self,
								 customer_id:	str,
								 query_vec:		list[float],
								 k:				int,
								 ) ->			list[tuple[float, MemoryEntryTemplate]]:
		result = []
		if k <= 0:
			return result

		rows = self.connection.execute(
					duckdb_entry['search'],
					(query_vec, customer_id, k),
					).fetchall()

		for customer_id, ticket_id, text, vec, ts, score in rows:
			entry = MemoryEntryTemplate(
				customer_id =	customer_id,
				ticket_id =		ticket_id,
				text =			text,
				vector =		list(vec),
				time_stamp =	ts,
				)
			result.append ((float(score), entry))

		return result
