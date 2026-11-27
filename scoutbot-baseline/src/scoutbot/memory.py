from pydantic import BaseModel
from typing import callable
from datetime import datetime

def _connect_to_database(path: str):
	...


class MemoryTemplate(BaseModel):
	''' What each memory consists of as saved in the database '''
	customer_id:	str
	ticket_id:		str
	text:			str
	vector:			list[float]
	time_stamp:		datetime


class MemoryStore(BaseModel):
	''' The actual memory object '''
	embedor:	callable
	connection:	callable

	def set_connection(self, path):
		'''connect to database'''
		self.connection = _connect_to_database(path)

	def create_table(memory_template: MemoryTemplate):
		'''Create a table with the categories of MemoryTemplate'''
		...

	def write(customer_id: str, ticket_id: str, text: str):
		''' Writes data into database '''
		...

	def recall(customer_id: str, query: str, min_score: float, k: int = 3):
		''' retrieve the top K relevant items from memory '''
		...

