"""Logging and progress helpers."""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import config

_CONFIGURED = False


def get_logger(name: str = "fbx") -> logging.Logger:
    global _CONFIGURED
    logger = logging.getLogger("fbx")
    if not _CONFIGURED:
        logger.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S")
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        logger.addHandler(sh)
        try:
            Path(config.LOG_DIR).mkdir(parents=True, exist_ok=True)
            fh = logging.FileHandler(Path(config.LOG_DIR) / "pipeline.log", encoding="utf-8")
            fh.setFormatter(fmt)
            logger.addHandler(fh)
        except OSError:
            pass
        logger.propagate = False
        _CONFIGURED = True
    return logger if name == "fbx" else logger.getChild(name)


def progress(iterable, desc: str = "", total=None):
    """tqdm progress bar when available, otherwise a plain iterator with periodic log lines."""
    try:
        from tqdm import tqdm
        return tqdm(iterable, desc=desc, total=total, leave=False)
    except ImportError:  # pragma: no cover
        log = get_logger()
        items = list(iterable)
        n = len(items)

        def gen():
            for i, x in enumerate(items, 1):
                if i == 1 or i % max(1, n // 10) == 0 or i == n:
                    log.info("%s %d/%d", desc, i, n)
                yield x
        return gen()
