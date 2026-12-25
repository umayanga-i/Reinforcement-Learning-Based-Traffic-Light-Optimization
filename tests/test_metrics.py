from traffic_control.episode import EpisodeResult
from traffic_control.metrics import collect
from traffic_control.reward import IntervalReward
from traffic_control.scenario_generator import NORMAL_TYPE, EMERGENCY_TYPE


def test_class_denominators_and_censoring():
    vehicles = [dict(id=k, type=t, origin=a, depart_seconds=0) for k, t, a in (
        ("n", NORMAL_TYPE, "N"), ("p", NORMAL_TYPE, "N"),
        ("e", EMERGENCY_TYPE, "S"), ("f", EMERGENCY_TYPE, "N"))]
    events = (dict(event="detected", vehicle="e", time_s=1),
              dict(event="detected", vehicle="f", time_s=3),
              dict(event="cleared", vehicle="e", elapsed_s=6))
    episode = EpisodeResult((), IntervalReward(), IntervalReward(10), (), {"n": 2, "e": 4}, events,
                            {"n", "e", "f"}, {"n"}, {"n": 0, "e": 1, "f": 2}, {"n": 10},
                            {"n": 5, "e": 7}, {}, {"e": "outbound", "f": "inbound"})
    row, trips = collect(dict(vehicles=vehicles, horizon_seconds=10), episode)
    assert row["normal_mean_wait_s_per_inserted"] == 2
    assert row["emergency_mean_wait_s_per_inserted"] == 2
    assert row["emergency_max_wait_s"] == 4
    assert row["overall_wait_vehicle_seconds"] == 6
    assert row["overall_mean_queue_vehicles"] == .6
    assert row["mean_queue_N_vehicles"] == .2
    assert row["overall_unfinished"] == 3
    assert row["overall_throughput_vehicles_per_hour"] == 720
    assert row["overall_arrivals_per_hour"] == 360
    assert trips[1]["observed_stopped_s"] is None and trips[1]["insertion_delay_s"] == 10
    assert row["mean_emergency_clearance_s"] == 6
    assert row["emergency_detected_without_clearance"] == 1
    assert trips[3]["emergency_clearance_s"] is None


def test_no_emergency():
    episode = EpisodeResult((), IntervalReward(), IntervalReward(10), (), {}, (), {"n"}, set(),
                            {"n": 0}, {}, {}, {}, {})
    row, _ = collect(dict(vehicles=[dict(id="n", type=NORMAL_TYPE, origin="E", depart_seconds=0)],
                          horizon_seconds=10), episode)
    assert row["emergency_generated"] == row["emergency_evaluated"] == 0
    assert row["normal_wait_vehicle_seconds"] == 0
    for field in ("emergency_wait_vehicle_seconds", "emergency_mean_wait_s_per_inserted",
                  "emergency_max_wait_s", "mean_emergency_clearance_s"):
        assert row[field] is None
