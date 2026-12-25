"""Seed-paired analysis of Phase 08 CSV exports."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median, stdev

import numpy as np
from scipy.stats import binomtest, t

from .config import SCENARIO_CELLS

SCENARIOS = ["-".join(cell) for cell in SCENARIO_CELLS]
CONTROLLERS = ("fixed-time", "dqn")
PRIMARY = "emergency_mean_delay_s_per_scheduled"
BOOTSTRAP_SEED = 4901
IDENTITY = ("pair_id", "route_sha256", "network_sha256", "sumo_seed", "manifest_sha256",
            "weights_sha256", "configuration_sha256", "step_seconds", "horizon_seconds")
METRICS = {}
for group in ("normal", "emergency", "overall"):
    for field, unit, direction in (
        ("mean_wait_s_per_inserted", "s/inserted vehicle", -1),
        ("mean_delay_s_per_scheduled", "s/scheduled vehicle", -1),
        ("wait_vehicle_seconds", "vehicle·s", -1), ("max_wait_s", "s", -1),
        ("mean_queue_vehicles", "vehicles", -1), ("throughput_vehicles_per_hour", "vehicles/h", 1),
        ("arrivals_per_hour", "vehicles/h", 1), ("arrived", "vehicles", 1),
        ("unfinished", "vehicles", -1), ("pending", "vehicles", -1),
        ("teleported", "vehicles", -1), ("junction_exits", "vehicles", 1),
        ("inserted", "vehicles", 0), ("scheduled", "vehicles", 0)):
        METRICS[f"{group}_{field}"] = unit, direction
for arm in "NESW":
    METRICS[f"mean_queue_{arm}_vehicles"] = "vehicles", -1
METRICS["mean_emergency_clearance_s"] = "s/cleared emergency", -1
for field in ("generated", "evaluated", "detected", "cleared", "detected_without_clearance"):
    METRICS[f"emergency_{field}"] = "vehicles", 0


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_table(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def number(value: str) -> float | None:
    if value.strip().lower() in ("", "na", "n/a", "nan"):
        return None
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Invalid measurement {value}")
    return result


def describe(values: list[float], paired: bool = False) -> dict:
    n = len(values)
    center = mean(values) if n else None
    sd = stdev(values) if n >= 2 else None
    low = high = None
    if sd is not None:
        if paired:
            rng = np.random.default_rng(BOOTSTRAP_SEED)
            samples = np.concatenate([rng.choice(values, size=(100, n)).mean(axis=1) for _ in range(100)])
            low, high = np.quantile(samples, [.025, .975])
        else:
            margin = t.ppf(.975, n - 1) * sd / math.sqrt(n)
            low, high = center - margin, center + margin
    return dict(n=n, mean=center, sd=sd, ci95_low=low, ci95_high=high)


def _index(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("Empty run table")
    required = {*IDENTITY, *METRICS, "scenario", "controller", "seed", "run_id", "split", "status"}
    missing = required - rows[0].keys()
    if missing:
        raise ValueError(f"Missing run columns: {sorted(missing)}")
    index, identifiers, pair_ids = {}, set(), {}
    for row in rows:
        scenario, controller = row["scenario"], row["controller"]
        key = scenario, int(row["seed"])
        if scenario not in SCENARIOS or controller not in CONTROLLERS or row["split"] != "testing":
            raise ValueError("Unexpected scenario, controller or split")
        if any(not row[k] for k in IDENTITY) or row["seed"] != row["sumo_seed"]:
            raise ValueError("Incomplete run identity")
        if any(row[k] != rows[0][k] for k in ("configuration_sha256", "network_sha256", "weights_sha256")):
            raise ValueError("Mixed experiments")
        group = index.setdefault(key, {})
        if (controller in group or row["run_id"] in identifiers or
                pair_ids.setdefault(row["pair_id"], key) != key):
            raise ValueError("Duplicate run or pair identity")
        if group and any(next(iter(group.values()))[k] != row[k] for k in IDENTITY):
            raise ValueError("Mismatched paired inputs")
        group[controller] = row
        identifiers.add(row["run_id"])
    return index


def _weight(metric: str) -> str | None:
    if metric.endswith("_mean_wait_s_per_inserted"):
        return metric.split("_")[0] + "_inserted"
    if metric.endswith("_mean_delay_s_per_scheduled"):
        return metric.split("_")[0] + "_scheduled"
    if metric == "mean_emergency_clearance_s":
        return "emergency_cleared"
    return None


def analyze(runs: Path, output: Path, label: str) -> None:
    index = _index(read_csv(runs))
    pairs, summaries, effects, tests = [], [], [], []
    for scenario in SCENARIOS:
        for metric, (unit, direction) in METRICS.items():
            base = dict(dataset=label, scenario=scenario, metric=metric, unit=unit)
            samples = {c: [] for c in CONTROLLERS}
            exposures = {c: [] for c in CONTROLLERS}
            differences, baselines = [], []
            for (cell, seed), group in sorted(index.items()):
                if cell != scenario:
                    continue
                values = []
                record = dict(base, seed=seed, pair_id=next(iter(group.values()))["pair_id"])
                for controller in CONTROLLERS:
                    row = group.get(controller, {})
                    status = row.get("status", "absent")
                    value = number(row[metric]) if status == "complete" else None
                    weight = _weight(metric)
                    if value is not None and weight:
                        count = number(row[weight])
                        if count is None or count <= 0:
                            value = None
                        else:
                            exposures[controller].append((value, count))
                    if value is not None:
                        samples[controller].append(value)
                    for field in ("emergency_generated", "emergency_evaluated", "emergency_cleared"):
                        record[f"{controller}_{field}"] = row.get(field) if status == "complete" else None
                    record[controller + "_status"] = status
                    record[controller] = value
                    values.append(value)
                fixed, dqn = values
                delta = None
                if fixed is not None and dqn is not None:
                    delta = dqn - fixed
                    differences.append(delta)
                    baselines.append(fixed)
                pairs.append(dict(record, difference=delta, improvement_pct=(
                    100 * direction * delta / fixed if delta is not None and fixed and direction else None)))
            for controller in CONTROLLERS:
                weighted = exposures[controller]
                denom = sum(n for _, n in weighted)
                summaries.append(dict(base, controller=controller, **describe(samples[controller]),
                                      vehicle_denominator=denom if _weight(metric) else None,
                                      vehicle_weighted_mean=sum(v*n for v, n in weighted)/denom if denom else None))
            effects.append(dict(base, **describe(differences, paired=True),
                                median_difference=median(differences) if differences else None,
                                improvement_pct=100 * direction * sum(differences) / sum(baselines)
                                if direction and sum(baselines) else None))
            if metric == PRIMARY:
                nonzero = [v for v in differences if v]
                p = binomtest(sum(v > 0 for v in nonzero), len(nonzero)).pvalue if nonzero else None
                tests.append(dict(base, pairs=len(differences), ties=len(differences)-len(nonzero),
                                  non_ties=len(nonzero), p_value=p, holm_p=None))
    previous = 0
    for rank, row in enumerate(sorted((r for r in tests if r["p_value"] is not None),
                                      key=lambda r: r["p_value"])):
        previous = min(1, max(previous, row["p_value"] * (len(SCENARIOS)-rank)))
        row["holm_p"] = previous
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("pairs", pairs), ("summary", summaries), ("comparison", effects), ("primary_tests", tests)):
        write_table(output / f"{name}.csv", rows)
    (output / "analysis.json").write_text(json.dumps(dict(dataset=label, runs_sha256=hashlib.sha256(
        runs.read_bytes()).hexdigest(), bootstrap_seed=BOOTSTRAP_SEED, bootstrap_draws=10000), indent=2))
