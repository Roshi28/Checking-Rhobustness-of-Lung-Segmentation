"""Remember which stages finished so that completed work is never silently overwritten."""
from __future__ import annotations

from datetime import datetime

import config
from utils.io_utils import read_json, write_json


def load_state() -> dict:
    return read_json(config.STATE_FILE, {}) or {}


def is_complete(stage: str) -> bool:
    return load_state().get(stage, {}).get("status") == "complete"


def mark(stage: str, status: str, **info) -> None:
    state = load_state()
    state[stage] = {"status": status, "time": datetime.now().isoformat(timespec="seconds"), **info}
    write_json(config.STATE_FILE, state)
