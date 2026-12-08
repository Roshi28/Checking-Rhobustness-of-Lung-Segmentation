"""Command-line entry point.   python main.py --stage <name> [--demo] [options]   (see README.md)"""
from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import config
import boundary_pipeline
from boundary_pipeline import BOUNDARY_ORDER, BOUNDARY_STAGES
from pipeline import ORDER, run_stage, StageInputError


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Foreign-body CXR research pipeline (CPU-friendly, resumable).")
    p.add_argument("--stage", required=True, choices=ORDER + list(BOUNDARY_STAGES) + ["all", "boundary_all"], help="stage to run; 'all' = original experiments, 'boundary_all' = baseline + boundary-overlap experiment")
    p.add_argument("--demo", action="store_true", help="demonstration mode: uses ./sample_data and writes to ./outputs_demo")
    p.add_argument("--dataset-root", help="override config.DATASET_ROOT")
    p.add_argument("--n-variants", type=int, help="synthetic variants per original image (boundary stages: object combinations per image, each rendered at every overlap level)")
    p.add_argument("--gen-mode", choices=["controlled", "random"])
    p.add_argument("--max-images", type=int, help="limit the number of original images (quick tests)")
    p.add_argument("--seed", type=int)
    p.add_argument("--epochs", type=int, help="classifier epochs")
    p.add_argument("--batch-size", type=int, help="classifier batch size")
    p.add_argument("--classifier-weights", choices=["imagenet", "none"])
    p.add_argument("--manifest-only", action="store_true", help="train_classifier: only write the leakage-safe manifest (train later / on Colab)")
    p.add_argument("--skip-classifier", action="store_true", help="with --stage all: leave classifier stages PENDING")
    p.add_argument("--force", action="store_true", help="recompute a completed stage and overwrite its outputs")
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    config.DEMO_MODE = a.demo
    if a.dataset_root:
        config.DATASET_ROOT = a.dataset_root
    if a.seed is not None:
        config.RANDOM_SEED = a.seed
    config.refresh(); config.ensure_dirs()
    from utils.logging_utils import get_logger
    log = get_logger()
    log.info("mode: %s | dataset: %s | outputs: %s", "DEMO" if a.demo else "FULL", config.EFFECTIVE_DATASET_ROOT, config.OUTPUT_ROOT)
    stages = ORDER if a.stage == "all" else (BOUNDARY_ORDER if a.stage == "boundary_all" else [a.stage])
    if a.stage == "all" and a.skip_classifier:
        stages = [s for s in stages if s not in ("train_classifier", "evaluate_classifier")]
    try:
        for s in stages:
            run_stage(s, a)
    except StageInputError as e:
        log.error("%s", e); return 2
    except FileNotFoundError as e:
        log.error("%s", e); return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
