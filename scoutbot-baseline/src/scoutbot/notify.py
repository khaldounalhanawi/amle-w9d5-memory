import sqlite3
from pathlib import Path
from typing import Optional, Union

LEDGER_SCHEMA = """
CREATE TABLE IF NOT EXISTS side_effects (
    key        TEXT PRIMARY KEY,
    detail     TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
)
"""


class AlreadySentError(RuntimeError):
	pass


class Ledger:
	def __init__(self, connection: sqlite3.Connection) -> None:
		self._conn = connection
		self._conn.execute(LEDGER_SCHEMA)
		self._conn.commit()

	@classmethod
	def at(cls, db_path: Union[str, Path]) -> "Ledger":
		return cls(sqlite3.connect(str(db_path), check_same_thread=False))

	@classmethod
	def in_memory(cls) -> "Ledger":
		return cls(sqlite3.connect(":memory:", check_same_thread=False))

	def already_done(self, key: str) -> bool:
		row = self._conn.execute(
			"SELECT 1 FROM side_effects WHERE key = ?", (key,)
		).fetchone()
		return row is not None

	def record(self, key: str, detail: str = "") -> None:
		self._conn.execute(
			"INSERT OR IGNORE INTO side_effects (key, detail) VALUES (?, ?)", (key, detail)
		)
		self._conn.commit()

	def entries(self) -> list:
		return self._conn.execute(
			"SELECT key, detail, created_at FROM side_effects ORDER BY created_at, key"
		).fetchall()


def reply_key(ticket_id: str) -> str:
	return f"{ticket_id}:send_reply"


def send_reply(
	ticket_id: str,
	text: str,
	ledger: Ledger,
	fail_after_send: int = 0,
	strict: bool = False,
	transport: Optional[list] = None,
) -> dict:
	key = reply_key(ticket_id)

	already = ledger.already_done(key)
	if already and strict:
		raise AlreadySentError(f"{key} was already sent")

	if not already:
		if transport is None:
			print(f"  [email -> customer] re: {ticket_id}: {text[:60]}...")
		else:
			transport.append({"ticket_id": ticket_id, "text": text})

		ledger.record(key, detail=f"replied to {ticket_id}")
	elif transport is None:
		print(f"  [no send] {key} is already in the ledger, so this attempt sent nothing")

	if fail_after_send > 0:
		_ATTEMPTS[key] = _ATTEMPTS.get(key, 0) + 1
		if _ATTEMPTS[key] <= fail_after_send:
			raise ConnectionError(
				f"mail gateway accepted {ticket_id} and then dropped the connection"
			)

	if already:
		return {"sent": False, "skipped": True, "key": key, "reason": "already sent"}
	return {"sent": True, "skipped": False, "key": key, "reason": "sent"}


_ATTEMPTS: dict = {}


def reset_flaky_counter() -> None:
	_ATTEMPTS.clear()
