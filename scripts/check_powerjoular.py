"""Verify a pinned local observer, optionally run a short no-inference smoke test."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from uuid import uuid4

from energy_benchmark.measurement.observer import Observer, preflight

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Explicitly run observer only (no CNN) for 3 seconds after readiness")
    args = parser.parse_args()
    lock_path = ROOT / "configs/powerjoular.lock.json"
    lock = json.loads(lock_path.read_text())
    binary = (lock_path.parent / lock["binary_path"]).resolve()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    run_id = uuid4().hex
    output = ROOT / "artifacts/results" / f"{stamp}_observer_compatibility_{run_id}"
    output.mkdir(parents=True, exist_ok=False)
    document = {"schema_version": "1.0", "result_type": "observer_compatibility",
                "run_id": run_id, "status": "failed", "lock": lock, "inference_executed": False}
    observer = None
    try:
        document["preflight"] = preflight(binary, lock)
        document["status"] = "preflight_only"
        if args.run:
            observer = Observer(binary, output / "observer")
            observer.start()
            # Compatibility interval only; deliberately no measured inference markers.
            time.sleep(3)
            observer.assert_alive()
            observer.close()
            document["observer"] = observer.sidecar(run_id=run_id, purpose="compatibility_no_inference")
            document["status"] = document["observer"]["status"]
    except (OSError, ValueError, RuntimeError, KeyboardInterrupt) as error:
        document["status"] = "failed"
        document["reason"] = str(error) or type(error).__name__
    finally:
        if observer is not None:
            observer.close()
            document["observer"] = observer.sidecar(run_id=run_id, purpose="compatibility_no_inference")
        result = output / "compatibility.json"
        with result.open("x") as stream:
            json.dump(document, stream, indent=2, allow_nan=False)
            stream.write("\n")
    print(json.dumps({"status": document["status"], "result_file": str(result),
                      "reason": document.get("reason", document.get("observer", {}).get("reason"))}, indent=2))
    return 1 if document["status"] == "failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
