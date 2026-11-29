from datetime import datetime, timezone

import pytest
from fastembed import TextEmbedding
from pydantic import ValidationError

from scoutbot.memory import *


# ---------- fixtures & helpers ------------ #

# Every concrete backend shipped in scoutbot.memory. A new backend is picked up
# automatically once it is imported in scoutbot/memory/__init__.py.
BACKENDS = [
	cls for cls in MemoryBackend.__subclasses__()
	if cls.__module__.startswith('scoutbot.memory')
]


@pytest.fixture(params= BACKENDS, ids= lambda cls: cls.__name__)
def backend_cls(request):
	''' Runs each test that uses it once per backend '''
	return request.param


@pytest.fixture(scope='module')
def embedder():
	''' Real embedding model, loaded once per test module (it is slow to load) '''
	model = TextEmbedding()
	def _embed(text: str) -> list[float]:
		return next(iter(model.embed([text]))).tolist()
	return _embed


# Tiny hand-made vectors so unit tests are fast and the scores are predictable
FAKE_VECTORS = {
	'cats':		[1.0, 0.0, 0.0],
	'dogs':		[0.0, 1.0, 0.0],
	'birds':	[0.0, 0.0, 1.0],
	'kittens':	[0.9, 0.1, 0.0],	# very close to 'cats'
	'pets':		[0.6, 0.5, 0.1],	# somewhere between cats and dogs
	'zero':		[0.0, 0.0, 0.0],
}

def fake_embedder(text: str) -> list[float]:
	return FAKE_VECTORS[text]


@pytest.fixture
def db_path(tmp_path):
	''' A fresh database file per test, cleaned up by pytest even if the test fails '''
	return str(tmp_path / 'tester.db')


@pytest.fixture
def backend(backend_cls, db_path):
	''' A ready-to-use backend with its table created '''
	instance = backend_cls(db_path)
	instance.create_table()
	return instance


@pytest.fixture
def fake_store(backend_cls, db_path):
	return MemoryStore(embedder= fake_embedder, backend= backend_cls(db_path))


def make_entry(customer_id='01', ticket_id='t01', text='cats', vector=None):
	return MemoryEntryTemplate(
		customer_id =	customer_id,
		ticket_id =		ticket_id,
		text =			text,
		vector =		vector if vector is not None else FAKE_VECTORS[text],
		time_stamp =	datetime.now(timezone.utc),
	)


# ---------- data model & interface ------------ #

def test_backendsAreDiscovered():
	assert {SqliteBackend, DuckdbBackend} <= set(BACKENDS)

def test_backendInterfaceIsAbstract():
	with pytest.raises(TypeError):
		MemoryBackend()

def test_incompleteBackendCannotBeCreated():
	class HalfBackend(MemoryBackend):
		def create_table(self) -> None: ...
		# upsert and cosine_similarity_search are missing

	with pytest.raises(TypeError):
		HalfBackend()

def test_entryRejectsMissingField():
	with pytest.raises(ValidationError):
		MemoryEntryTemplate(customer_id='01', ticket_id='t01', text='hi', vector=[1.0])

def test_entryRejectsBadVector():
	with pytest.raises(ValidationError):
		make_entry(vector=['not', 'a', 'number'])


# ---------- backend (runs once per backend) ------------ #

def test_dataSurvivesReconnect(backend_cls, backend, db_path):
	backend.upsert(make_entry())
	backend.connection.close()		# DuckDB allows only one open connection per file

	reopened = backend_cls(db_path)
	reopened.create_table()		# must not wipe existing data
	found = reopened.cosine_similarity_search('01', FAKE_VECTORS['cats'], k=5)
	assert [entry.text for _, entry in found] == ['cats']

def test_upsertOverwritesSameTicket(backend):
	backend.upsert(make_entry(ticket_id='t01', text='cats'))
	backend.upsert(make_entry(ticket_id='t01', text='dogs'))

	found = backend.cosine_similarity_search('01', FAKE_VECTORS['dogs'], k=5)
	assert len(found) == 1
	assert found[0][1].text == 'dogs'

def test_searchOnlyReturnsOwnCustomer(backend):
	backend.upsert(make_entry(customer_id='01', text='cats'))
	backend.upsert(make_entry(customer_id='02', text='kittens'))

	found = backend.cosine_similarity_search('01', FAKE_VECTORS['cats'], k=5)
	assert [entry.customer_id for _, entry in found] == ['01']

def test_searchIsSortedAndCappedAtK(backend):
	for i, text in enumerate(['dogs', 'cats', 'birds', 'kittens']):
		backend.upsert(make_entry(ticket_id=f't{i}', text=text))

	found = backend.cosine_similarity_search('01', FAKE_VECTORS['cats'], k=2)
	scores = [score for score, _ in found]

	assert [entry.text for _, entry in found] == ['cats', 'kittens']
	assert scores == sorted(scores, reverse=True)
	assert all(-1.0 <= s <= 1.0 for s in scores)

def test_entryRoundTrips(backend):
	''' What comes out must equal what went in, field by field '''
	original = make_entry(text='pets')
	backend.upsert(original)

	_, stored = backend.cosine_similarity_search('01', FAKE_VECTORS['pets'], k=1)[0]
	assert stored.customer_id == original.customer_id
	assert stored.ticket_id == original.ticket_id
	assert stored.text == original.text
	assert stored.vector == pytest.approx(original.vector)
	assert stored.time_stamp == original.time_stamp


# ---------- memory store (fake embedder) ------------ #

def test_writeThenRecallExactMatch(fake_store):
	fake_store.write('01', 't01', 'cats')
	assert fake_store.recall('01', 'cats') == ['cats']

def test_recallDropsLowScores(fake_store):
	fake_store.write('01', 't01', 'cats')
	fake_store.write('01', 't02', 'dogs')		# orthogonal to cats -> score 0
	assert fake_store.recall('01', 'kittens', min_score=0.5) == ['cats']

def test_recallRespectsK(fake_store):
	fake_store.write('01', 't01', 'cats')
	fake_store.write('01', 't02', 'kittens')
	fake_store.write('01', 't03', 'pets')
	assert fake_store.recall('01', 'cats', min_score=0.0, k=2) == ['cats', 'kittens']

def test_recallUnknownCustomer(fake_store):
	fake_store.write('01', 't01', 'cats')
	assert fake_store.recall('99', 'cats') == []


# ---------- edge cases & errors ------------ #

def test_wrongEmbedder(backend_cls, db_path):
	''' Passing the model object instead of a function should fail loudly '''
	store = MemoryStore(embedder= TextEmbedding(), backend= backend_cls(db_path))
	with pytest.raises(TypeError):
		store.recall('21', 'what is your name?')

def test_noDataBase(backend_cls, db_path, embedder):
	store = MemoryStore(embedder= embedder, backend= backend_cls(db_path))
	assert store.recall('21', 'what is your name?') == []

def test_zeroVectorDoesNotCrash(fake_store):
	fake_store.write('01', 't01', 'cats')
	assert fake_store.recall('01', 'zero') == []

def test_kZeroReturnsNothing(fake_store):
	fake_store.write('01', 't01', 'cats')
	assert fake_store.recall('01', 'cats', k=0) == []


# ---------- semantic recall (real model) ------------ #

@pytest.fixture
def john_store(backend_cls, db_path, embedder):
	store = MemoryStore(embedder= embedder, backend= backend_cls(db_path))
	store.write('01', 't01', 'my name is John')
	store.write('01', 't02', 'my age is 8')
	store.write('01', 't03', 'my favorite movie is the matrix')
	return store

def test_searchComprehension(john_store):
	assert john_store.recall('01', 'am I underage?', k=1) == ['my age is 8']

def test_paraphrasedQueryFindsName(john_store):
	assert john_store.recall('01', 'what am I called?', k=1) == ['my name is John']

def test_updatedMemoryReplacesOld(john_store):
	john_store.write('01', 't03', 'my favorite movie is pulp fiction')
	assert john_store.recall('01', 'which film do I like most?', k=1) == ['my favorite movie is pulp fiction']

def test_otherCustomerCannotSeeMemories(john_store):
	assert john_store.recall('02', 'what is my name?') == []
