"""Explicit synthetic measurements for offline analysis and visualization."""

import pytest
from PIL import Image

from traffic_control.analysis import analyze, read_csv, write_table, METRICS, PRIMARY, IDENTITY
from traffic_control.visualization import visualize, WAIT


def fixture_rows():
    rows = []
    for i, (fixed, dqn) in enumerate(((10, 8), (20, 16), (0, 0), (6, None))):
        for controller, value in (("fixed-time", fixed), ("dqn", dqn)):
            if value is None:
                continue
            row = dict.fromkeys(IDENTITY, "synthetic")
            row.update(dict.fromkeys(METRICS, ""))
            row.update(scenario="low-symmetric", split="testing", status="complete", controller=controller,
                       seed=i, sumo_seed=i, pair_id=str(i), run_id=f"{i}-{controller}", overall_inserted=i+1,
                       emergency_scheduled=1, normal_throughput_vehicles_per_hour=value)
            row[WAIT] = row[PRIMARY] = value
            rows.append(row)
    return rows


def test_statistics(tmp_path):
    path = tmp_path / "runs.csv"
    write_table(path, fixture_rows())
    analyze(path, tmp_path, "Synthetic fixture")

    def select(table, metric, **extra):
        return next(r for r in read_csv(tmp_path / (table+".csv")) if r["scenario"] == "low-symmetric"
                    and r["metric"] == metric and all(r[k] == v for k, v in extra.items()))

    row = select("summary", WAIT, controller="fixed-time")
    assert int(row["n"]) == 4 and float(row["mean"]) == 9
    assert float(row["vehicle_weighted_mean"]) == 7.4
    assert float(row["ci95_high"]) == pytest.approx(22.378, abs=.02)
    effect = select("comparison", WAIT)
    assert int(effect["n"]) == 3 and float(effect["mean"]) == -2 and float(effect["sd"]) == 2
    assert float(effect["ci95_low"]) == -4 and float(effect["ci95_high"]) == 0
    assert float(effect["improvement_pct"]) == 20
    assert float(select("comparison", "normal_throughput_vehicles_per_hour")["improvement_pct"]) == -20
    assert select("pairs", WAIT, seed="2")["improvement_pct"] == ""
    assert select("pairs", WAIT, seed="3")["dqn_status"] == "absent"
    assert select("comparison", "mean_emergency_clearance_s")["mean"] == ""
    test = select("primary_tests", PRIMARY)
    assert test["ties"] == "1" and float(test["p_value"]) == .5 and float(test["holm_p"]) == 1


def test_pair_identity(tmp_path):
    rows = fixture_rows()
    rows[1]["route_sha256"] = "different"
    path = tmp_path / "runs.csv"
    write_table(path, rows)
    with pytest.raises(ValueError, match="Mismatched"):
        analyze(path, tmp_path, "Synthetic fixture")


def test_figures_with_missing_cells(tmp_path):
    path = tmp_path / "runs.csv"
    write_table(path, fixture_rows()[:1])
    analyze(path, tmp_path, "Synthetic fixture")
    row = next(r for r in read_csv(tmp_path / "summary.csv") if r["metric"] == WAIT and r["n"] == "1")
    assert row["ci95_low"] == row["sd"] == ""
    episodes = tmp_path / "episodes.csv"
    write_table(episodes, [dict(split="training", episode=1, normal_inserted=1, emergency_inserted=0,
                                normal_wait_vehicle_seconds=3, emergency_wait_vehicle_seconds=None, reward=0)])
    visualize(tmp_path, episodes, tmp_path)
    pngs = list(tmp_path.glob("*.png"))
    assert len(pngs) == 11
    for file in pngs:
        with Image.open(file) as image:
            assert min(image.info["dpi"]) >= 300
