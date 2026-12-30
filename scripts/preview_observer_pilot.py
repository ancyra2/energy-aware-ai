"""Validate and print a proposed observer pilot; never import/run inference."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import yaml


from energy_benchmark.benchmark.observer_plan import build_plan


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/observer_pilot.yaml"))
    args = parser.parse_args()
    try:
        raw = args.config.read_bytes()
        config = yaml.safe_load(raw)
        if not isinstance(config, dict):
            raise ValueError("config must be a YAML mapping")
        plan = build_plan(config)
        plan["config_sha256"] = hashlib.sha256(raw).hexdigest()
        source = (args.config.parent / config["source_config"]).resolve()
        plan["source_config_path"] = str(source)
        plan["source_config_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
        # Hash only; no checkpoint loading, subprocesses, sensors, or filesystem writes.
        print(json.dumps(plan, indent=2, allow_nan=False))
    except (OSError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
