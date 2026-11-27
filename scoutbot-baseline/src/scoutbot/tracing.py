import inspect
import json
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator, Optional

from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from langgraph.errors import GraphBubbleUp
from opentelemetry.sdk.trace.export import (
	ConsoleSpanExporter,
	SimpleSpanProcessor,
	SpanExporter,
	SpanExportResult,
)
from opentelemetry.trace import Status, StatusCode, Tracer

DEFAULT_SPAN_PATH = Path(__file__).resolve().parents[2] / "scoutbot_spans.jsonl"

SERVICE_NAME = "scoutbot"
RUN_SPAN_NAME = "scoutbot.run"

ATTR_NODE = "scoutbot.node"
ATTR_RUN_ID = "scoutbot.run_id"


class JsonlSpanExporter(SpanExporter):
	def __init__(self, path: Optional[Path] = None) -> None:
		self.path = Path(path) if path else DEFAULT_SPAN_PATH

	def export(self, spans) -> SpanExportResult:
		with open(self.path, "a") as f:
			for span in spans:
				f.write(json.dumps(_span_to_record(span)) + "\n")
		return SpanExportResult.SUCCESS

	def shutdown(self) -> None:
		pass


def _span_to_record(span) -> dict:
	ctx = span.get_span_context()
	duration_ms = (span.end_time - span.start_time) / 1e6
	attrs = dict(span.attributes or {})
	return {
		"name": span.name,
		"trace_id": f"{ctx.trace_id:032x}",
		"span_id": f"{ctx.span_id:016x}",
		"parent_id": f"{span.parent.span_id:016x}" if span.parent else None,
		"run_id": attrs.get(ATTR_RUN_ID),
		"node": attrs.get(ATTR_NODE),
		"status": span.status.status_code.name,
		"duration_ms": round(duration_ms, 2),
	}


def build_tracer(
	service: str = SERVICE_NAME,
	to_console: bool = True,
	span_path: Optional[Path] = None,
	extra_exporter: Optional[SpanExporter] = None,
) -> Tracer:
	provider = TracerProvider(resource=Resource.create({"service.name": service}))
	if span_path is not None:
		provider.add_span_processor(SimpleSpanProcessor(JsonlSpanExporter(span_path)))
	if to_console:
		provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
	if extra_exporter is not None:
		provider.add_span_processor(SimpleSpanProcessor(extra_exporter))
	return provider.get_tracer(service)


def trace_node(fn: Callable, name: str, tracer: Tracer) -> Callable:
	def wrapper(*args, **kwargs):
		state = args[0] if args else kwargs.get("state")
		run_id = (state or {}).get("ticket_id") or "unknown"
		with tracer.start_as_current_span(f"node.{name}") as span:
			span.set_attribute(ATTR_NODE, name)
			span.set_attribute(ATTR_RUN_ID, run_id)
			try:
				result = fn(*args, **kwargs)
			except GraphBubbleUp:
				span.add_event("langgraph.interrupt")
				span.set_status(Status(StatusCode.OK))
				raise
			except Exception as exc:
				span.set_status(Status(StatusCode.ERROR, str(exc)))
				span.record_exception(exc)
				raise
			span.set_status(Status(StatusCode.OK))
			return result

	try:
		wrapper.__signature__ = inspect.signature(fn)
	except (ValueError, TypeError):
		pass
	wrapper.__name__ = name
	return wrapper


@contextmanager
def run_span(tracer: Tracer, run_id: str):
	with tracer.start_as_current_span(RUN_SPAN_NAME) as span:
		span.set_attribute(ATTR_RUN_ID, run_id)
		yield span
		span.set_status(Status(StatusCode.OK))


def read_spans(span_path: Optional[Path] = None) -> list:
	path = Path(span_path) if span_path else DEFAULT_SPAN_PATH
	if not path.exists():
		return []
	records = []
	with open(path) as f:
		for line in f:
			line = line.strip()
			if line:
				records.append(json.loads(line))
	return records
