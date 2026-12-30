"""Opt-in PowerJoular compatibility plumbing, not an energy measurement backend.

Never integrates power. No imports from benchmark/model modules. Callers own the
workload boundary; CSV timestamps cannot reconstruct internal sampling windows.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import io
import math
import os
from pathlib import Path
import platform
import signal
import subprocess
import time
from typing import Any, Callable

HEADER = ["Date", "CPU Utilization", "Total Power", "CPU Power", "GPU Power"]


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inspect_csv(path: Path, *, final: bool = False) -> dict[str, Any]:
    """Validate complete rows. Preserve raw readings on disk, report timing only."""
    if not path.exists():
        if final:
            raise ValueError("observer CSV missing")
        return {"rows": 0, "timestamps_utc": [], "gap_seconds": [], "duplicate_timestamps": 0}
    text = path.read_text(encoding="utf-8")
    if text and not text.endswith("\n"):
        if final:
            raise ValueError("observer CSV has a truncated final row")
        text = text.rsplit("\n", 1)[0] + "\n" if "\n" in text else ""
    if not text:
        if final:
            raise ValueError("observer CSV empty")
        return {"rows": 0, "timestamps_utc": [], "gap_seconds": [], "duplicate_timestamps": 0}
    rows = csv.reader(io.StringIO(text))
    if next(rows) != HEADER:
        raise ValueError("unexpected PowerJoular CSV header/version")
    times = []
    for row in rows:
        if len(row) != 5:
            raise ValueError("malformed observer CSV row")
        stamp = datetime.strptime(row[0].strip(), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
        values = [float(value) for value in row[1:]]
        if not all(math.isfinite(value) and value >= 0 for value in values):
            raise ValueError("unavailable, negative or nonfinite observer reading")
        if values[0] > 1:
            raise ValueError("CPU utilization outside [0, 1]")
        times.append(stamp)
    gaps = [(right - left).total_seconds() for left, right in zip(times, times[1:])]
    if any(gap < 0 for gap in gaps):
        raise ValueError("observer wall clock moved backwards")
    return {"rows": len(times), "timestamps_utc": [t.isoformat() for t in times],
            "gap_seconds": gaps, "duplicate_timestamps": gaps.count(0),
            "sampling_window_boundaries_available": False,
            "power_domain_verified": False}


def preflight(binary: Path, lock: dict[str, Any], *, proc: Path = Path("/proc"),
              machine: str | None = None, libc: str | None = None) -> dict[str, Any]:
    """Read-only compatibility checks; does not execute the binary or use sudo."""
    if digest(binary) != lock["binary_sha256"]:
        raise ValueError("observer executable hash mismatch")
    if not os.access(binary, os.X_OK):
        raise ValueError("observer executable is not executable")
    if (machine or platform.machine()) != lock["architecture"]:
        raise ValueError("observer requires aarch64")
    model = (proc / "device-tree/model").read_text().strip("\x00\n")
    if not model.startswith("Raspberry Pi 5 Model B"):
        raise ValueError("observer requires an identified Raspberry Pi 5 Model B")
    libc = libc or os.confstr("CS_GNU_LIBC_VERSION")
    if not libc or not libc.startswith("glibc "):
        raise ValueError("glibc version unavailable")
    version = tuple(int(x) for x in libc.split()[1].split("."))
    if version < tuple(int(x) for x in lock["minimum_glibc"].split(".")):
        raise ValueError("glibc is older than pinned binary requirement")
    # Fail closed on unreadable process identity rather than stopping other users' jobs.
    for directory in proc.iterdir():
        if not directory.name.isdigit():
            continue
        try:
            name = (directory / "comm").read_text().strip().lower()
        except FileNotFoundError:
            continue  # process exited
        if name.startswith("powerjoular"):
            raise ValueError(f"existing PowerJoular process: {directory.name}")
    return {"board": model, "architecture": lock["architecture"], "libc": libc,
            "binary_sha256": lock["binary_sha256"], "runtime_validated": False}


class Observer:
    """Own exactly one subprocess; all clocks/process creation injectable for tests."""

    def __init__(self, binary: Path, directory: Path, *, popen: Callable = subprocess.Popen,
                 monotonic_ns: Callable = time.monotonic_ns,
                 utc_now: Callable = lambda: datetime.now(timezone.utc),
                 sleep: Callable = time.sleep, startup_seconds: float = 10,
                 stop_seconds: float = 3, isolated_session: bool = True) -> None:
        if any(not math.isfinite(x) or x <= 0 for x in (startup_seconds, stop_seconds)):
            raise ValueError("observer deadlines must be positive and finite")
        self.binary = binary.resolve()
        self.directory = directory.resolve()
        self.csv = self.directory / "raw.csv"
        self.popen, self.clock, self.utc, self.sleep = popen, monotonic_ns, utc_now, sleep
        self.startup_seconds, self.stop_seconds = startup_seconds, stop_seconds
        self.isolated_session = isolated_session
        self.process = None
        self.streams = []
        self.events: dict[str, Any] = {}
        self.state = "new"
        self.failure: str | None = None
        self.shutdown = None
        self.argv = [str(self.binary), "-d", "-f", str(self.csv)]

    def stamp(self) -> dict[str, Any]:
        before = self.clock()
        utc = self.utc().isoformat()
        return {"monotonic_before_ns": before, "utc": utc,
                "monotonic_after_ns": self.clock()}

    def start(self) -> None:
        if self.state != "new":
            raise RuntimeError("observer is single-use")
        self.state = "starting"
        try:
            self.directory.mkdir(parents=True, exist_ok=False)
            for name in ("stdout.log", "stderr.log"):
                self.streams.append((self.directory / name).open("xb"))
            self.events["launch"] = self.stamp()
            env = dict(os.environ, TZ="UTC", LC_ALL="C")
            self.process = self.popen(self.argv, stdout=self.streams[0], stderr=self.streams[1],
                                      stdin=subprocess.DEVNULL, env=env, shell=False,
                                      start_new_session=self.isolated_session)
            deadline = self.clock() + int(self.startup_seconds * 1e9)
            while True:
                self.assert_alive()
                if self.clock() >= deadline:
                    raise TimeoutError("observer startup timed out before two CSV rows")
                if inspect_csv(self.csv)["rows"] >= 2:
                    self.events["ready"] = self.stamp()
                    self.state = "ready"
                    return
                self.sleep(0.1)
        except BaseException as error:
            self.failure = str(error) or type(error).__name__
            self.close()
            raise

    def assert_alive(self) -> None:
        if self.process is None or self.process.poll() is not None:
            raise RuntimeError("observer exited or was not started")

    def begin_measured(self) -> None:
        if self.state != "ready":
            raise RuntimeError("observer is not ready for measured boundary")
        self.assert_alive()
        self.events["measured_start"] = self.stamp()
        self.state = "measuring"

    def end_measured(self) -> None:
        if self.state != "measuring":
            raise RuntimeError("no measured window is active")
        self.events["measured_end"] = self.stamp()
        self.assert_alive()
        self.state = "finished"

    def close(self) -> None:
        """Bounded SIGINT -> terminate -> kill, never targets unrelated processes."""
        if self.state == "closed":
            return
        self.events["stop_requested"] = self.stamp()
        try:
            if self.process is not None:
                if self.process.poll() is None:
                    for label, action in (("sigint", lambda: self.process.send_signal(signal.SIGINT)),
                                          ("terminate", self.process.terminate), ("kill", self.process.kill)):
                        self.shutdown = label
                        try:
                            action()
                        except ProcessLookupError:
                            pass
                        try:
                            self.process.wait(timeout=self.stop_seconds)
                            break
                        except subprocess.TimeoutExpired:
                            if label == "kill":
                                self.failure = "observer did not exit after kill"
                elif self.shutdown is None:
                    self.shutdown = "already_exited"
                    self.failure = self.failure or "observer exited before cleanup"
        finally:
            for stream in self.streams:
                stream.close()
            self.events["closed"] = self.stamp()
            self.state = "closed"

    def sidecar(self, *, run_id: str, purpose: str) -> dict[str, Any]:
        if self.state != "closed":
            raise RuntimeError("close observer before serializing final sidecar")
        reason = self.failure
        if "measured_start" in self.events and "measured_end" not in self.events:
            reason = reason or "measured window did not finish"
        quality = None
        try:
            quality = inspect_csv(self.csv, final=True)
            if quality["rows"] < 2:
                reason = reason or "fewer than two observer rows"
            if quality["duplicate_timestamps"]:
                reason = reason or "duplicate observer timestamps"
            if self.process is not None and self.process.returncode != 0:
                reason = reason or "observer returned nonzero exit status"
            if self.shutdown != "sigint":
                reason = reason or "observer did not stop gracefully"
            stdout = (self.directory / "stdout.log").read_text()
            if "Platform: rbp5b1.0-64" not in stdout:
                reason = reason or "Pi 5 regression path not confirmed by observer debug output"
        except (OSError, ValueError) as error:
            reason = reason or str(error)
        return {"schema_version": "1.0", "result_type": "observer_lifecycle",
                "run_id": run_id, "purpose": purpose,
                "status": "failed" if reason else "completed", "reason": reason,
                "source_kind": "model_estimate", "calibration_scope": "unknown",
                "local_physical_validation": False, "argv": self.argv,
                "events": self.events, "shutdown": self.shutdown, "csv_quality": quality,
                "exit_code": None if self.process is None else self.process.returncode,
                "raw_files": {p.name: {"path": str(p), "sha256": digest(p)}
                              for p in (self.csv, self.directory / "stdout.log", self.directory / "stderr.log") if p.exists()},
                "note": "Raw upstream power/totals are unvalidated estimator output; no integration or energy metric produced by this wrapper."}
