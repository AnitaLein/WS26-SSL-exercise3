"""Unified CSV logger for all Exercise 3 benchmarks and training evaluations."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

COLUMNS = [
    "timestamp",
    "test_suite",
    "scenario",
    "model_tag",
    "seed",
    "trials",
    "pass_attempted_pct",
    "pass_through_pct",
    "pass_received_pct",
    "goal_pct",
    "avg_time_to_pass_s",
    "avg_time_to_receive_s",
    "avg_time_to_goal_s",
    "official_intercept_pct",
    "deflected_only_pct",
    "goalie_save_pct",
    "avg_intercept_time_s",
    "oob_sideline_pct",
    "oob_endline_pct",
    "stationary_pct",
    "blue_ooa_count",
    "yellow_ooa_count",
    "blue_crash_fouls",
    "yellow_crash_fouls",
]


@dataclass
class BenchmarkRecord:
    test_suite: str
    scenario: str
    model_tag: str
    seed: int
    trials: int
    timestamp: str = ""

    # Attack / Blue Funnel
    pass_attempted_pct: Optional[float] = None
    pass_through_pct: Optional[float] = None
    pass_received_pct: Optional[float] = None
    goal_pct: Optional[float] = None
    avg_time_to_pass_s: Optional[float] = None
    avg_time_to_receive_s: Optional[float] = None
    avg_time_to_goal_s: Optional[float] = None

    # Defense / Yellow
    official_intercept_pct: Optional[float] = None
    deflected_only_pct: Optional[float] = None
    goalie_save_pct: Optional[float] = None
    avg_intercept_time_s: Optional[float] = None

    # Errors & Fouls
    oob_sideline_pct: Optional[float] = None
    oob_endline_pct: Optional[float] = None
    stationary_pct: Optional[float] = None
    blue_ooa_count: Optional[int] = None
    yellow_ooa_count: Optional[int] = None
    blue_crash_fouls: Optional[int] = None
    yellow_crash_fouls: Optional[int] = None


def log_benchmark(
    record: BenchmarkRecord,
    csv_path: str | Path = "results/benchmark_log.csv",
) -> Path:
    """Append a single BenchmarkRecord row to the shared CSV file."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if not record.timestamp:
        record.timestamp = datetime.now().isoformat(timespec="seconds")

    row = asdict(record)
    file_exists = path.exists() and path.stat().st_size > 0

    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if not file_exists:
            writer.writeheader()
        writer.writerow({k: ("" if row[k] is None else row[k]) for k in COLUMNS})

    return path