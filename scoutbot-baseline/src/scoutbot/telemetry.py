import json
from pathlib import Path
from typing import Optional

DEFAULT_LOG_PATH = Path(__file__).resolve().parents[2] / "scoutbot_log.jsonl"


def log_step(ticket_id: str, step_number: int, step, duration_ms: float, log_path: Optional[Path] = None) -> None:
	path = Path(log_path) if log_path else DEFAULT_LOG_PATH
	record = {
		"ticket_id": ticket_id,
		"step": step_number,
		"tool": step.action,
		"duration_ms": round(duration_ms, 1),
		"errored": _step_errored(step),
	}
	with open(path, "a") as f:
		f.write(json.dumps(record) + "\n")


def _step_errored(step) -> bool:
	obs = step.observation
	if not isinstance(obs, dict):
		return False
	if "error" in obs:
		return True
	if obs.get("return_code") not in (None, 0):
		return True
	return False


def read_log(log_path: Optional[Path] = None) -> list:
	path = Path(log_path) if log_path else DEFAULT_LOG_PATH
	if not path.exists():
		return []
	records = []
	with open(path) as f:
		for line in f:
			line = line.strip()
			if line:
				records.append(json.loads(line))
	return records
