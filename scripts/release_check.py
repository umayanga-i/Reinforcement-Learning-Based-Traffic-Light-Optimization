"""Verify coverage and shared inputs before labeling figures as production."""
from collections import defaultdict
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def verify() -> None:
    run = ROOT / "results/training/submission"
    raw = ROOT / "results/raw/submission"
    settings = json.loads((run / "configuration.json").read_text())["settings"]
    status = json.loads((run / "status.json").read_text())
    if (status != {"status": "complete", "episodes": 120}
            or settings["scenario"]["emergency_probability"] != .005
            or json.loads((raw / "status.json").read_text())["status"] != "complete"):
        raise ValueError("Incomplete production run or incorrect research profile")
    pairs = defaultdict(list)
    with (raw / "runs.csv").open() as stream:
        for row in csv.DictReader(stream):
            pairs[(row["scenario"], int(row["seed"]))].append(row)
    cells = [f"{d}-{a}" for a in ("symmetric", "asymmetric") for d in ("low", "moderate", "high")]
    expected = {(cell, 200000 + i + 6*r) for i, cell in enumerate(cells) for r in range(10)}
    if set(pairs) != expected:
        raise ValueError("Incomplete held-out seed matrix")
    shared = ("pair_id", "manifest_sha256", "route_sha256", "network_sha256", "configuration_sha256",
              "weights_sha256", "sumo_seed", "step_seconds", "horizon_seconds")
    for key, rows in pairs.items():
        if (len(rows) != 2 or {r["controller"] for r in rows} != {"fixed-time", "dqn"}
                or any(r["status"] != "complete" for r in rows)
                or any(rows[0][f] != rows[1][f] for f in shared)):
            raise ValueError(f"Inconsistent controller pair {key}")
    print("Verified 60 complete held-out pairs (120 controller runs)")


if __name__ == "__main__":
    verify()
