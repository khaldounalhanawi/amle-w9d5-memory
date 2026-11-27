import pytest

from scoutbot.notify import (
	AlreadySentError,
	Ledger,
	reply_key,
	reset_flaky_counter,
	send_reply,
)


@pytest.fixture(autouse=True)
def _fresh_counter():
	reset_flaky_counter()
	yield
	reset_flaky_counter()


def test_one_call_sends_one_email_and_records_it():
	ledger = Ledger.in_memory()
	sent = []

	outcome = send_reply("T-1", "Sorry about that.", ledger, transport=sent)

	assert outcome["sent"] is True
	assert outcome["key"] == "T-1:send_reply"
	assert len(sent) == 1
	assert ledger.already_done("T-1:send_reply") is True


def test_a_second_call_sends_nothing():
	ledger = Ledger.in_memory()
	sent = []

	send_reply("T-1", "Sorry about that.", ledger, transport=sent)
	outcome = send_reply("T-1", "Sorry about that.", ledger, transport=sent)

	assert outcome["skipped"] is True
	assert outcome["reason"] == "already sent"
	assert len(sent) == 1


def test_a_failure_after_the_send_still_leaves_the_ledger_row_behind():
	ledger = Ledger.in_memory()
	sent = []

	with pytest.raises(ConnectionError):
		send_reply("T-1", "Sorry.", ledger, fail_after_send=1, transport=sent)

	assert len(sent) == 1
	assert ledger.already_done(reply_key("T-1")) is True

	outcome = send_reply("T-1", "Sorry.", ledger, fail_after_send=1, transport=sent)
	assert outcome["skipped"] is True
	assert len(sent) == 1


def test_three_attempts_one_email():
	ledger = Ledger.in_memory()
	sent = []

	for _ in range(3):
		try:
			send_reply("T-1", "Sorry.", ledger, fail_after_send=2, transport=sent)
		except ConnectionError:
			pass

	assert len(sent) == 1
	assert len(ledger.entries()) == 1


def test_without_a_ledger_the_same_sequence_sends_three():
	sent = []

	for _ in range(3):
		try:
			send_reply("T-1", "Sorry.", Ledger.in_memory(), fail_after_send=2, transport=sent)
		except ConnectionError:
			pass

	assert len(sent) == 3


def test_the_key_is_derived_from_the_ticket_so_it_is_stable():
	assert reply_key("T-1") == reply_key("T-1")
	assert reply_key("T-1") != reply_key("T-2")


def test_different_tickets_are_different_actions():
	ledger = Ledger.in_memory()
	sent = []

	send_reply("T-1", "Sorry.", ledger, transport=sent)
	send_reply("T-2", "Sorry.", ledger, transport=sent)

	assert len(sent) == 2
	assert len(ledger.entries()) == 2


def test_strict_mode_raises_instead_of_shrugging():
	ledger = Ledger.in_memory()
	send_reply("T-1", "Sorry.", ledger, transport=[])

	with pytest.raises(AlreadySentError):
		send_reply("T-1", "Sorry.", ledger, strict=True, transport=[])


def test_recording_the_same_key_twice_is_harmless():
	ledger = Ledger.in_memory()

	ledger.record("k", "first")
	ledger.record("k", "second")

	assert len(ledger.entries()) == 1
	assert ledger.entries()[0][1] == "first"


def test_a_file_backed_ledger_outlives_the_object_that_wrote_it(tmp_path):
	db = tmp_path / "ledger.db"
	sent = []

	send_reply("T-1", "Sorry.", Ledger.at(db), transport=sent)
	outcome = send_reply("T-1", "Sorry.", Ledger.at(db), transport=sent)

	assert outcome["skipped"] is True
	assert len(sent) == 1


def test_an_in_memory_ledger_does_not(tmp_path):
	sent = []

	send_reply("T-1", "Sorry.", Ledger.in_memory(), transport=sent)
	send_reply("T-1", "Sorry.", Ledger.in_memory(), transport=sent)

	assert len(sent) == 2
