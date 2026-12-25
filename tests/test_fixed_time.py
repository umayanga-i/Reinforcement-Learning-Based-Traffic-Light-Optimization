from dataclasses import replace
from itertools import groupby
import sys
import json

import pytest

from main import main
from traffic_control.config import FixedTime, Signal, load_settings
from traffic_control.episode import run_scenario
from traffic_control.fixed_time import FixedSchedule
from traffic_control.scenario_generator import prepare_scenario
from traffic_control.signal_safety import AppliedSignal, Stage


def test_interrupted_slot_advances_once_and_pending_slot_is_preserved():
    plan = FixedSchedule(FixedTime())
    ordinary = AppliedSignal(0, None, 0, None, 0, 0, Stage.GREEN, "controller")
    priority = replace(ordinary, priority_action=2, target_action=2, reason="priority")
    plan.observe(ordinary)
    plan.observe(priority)
    plan.observe(priority)
    assert plan.request == 1 and plan.served_s == 0
    for _ in range(10):
        plan.observe(replace(ordinary, green_action=1))
    assert plan.request == 2


@pytest.mark.parametrize("probability", [0, 1])
def test_generated_baseline(tmp_path, probability, monkeypatch):
    settings = load_settings()
    scenario = replace(settings.scenario, low=4, demand_seconds=8, clearance_seconds=132,
                       emergency_probability=probability)
    settings = replace(settings, fixed_time=FixedTime((0, 2, 3, 1), (5, 6, 4, 3)),
                       signal=Signal(3, 50, 2, 1))
    bundle = prepare_scenario(scenario, settings.seeds, "validation", "low", "symmetric", 0, tmp_path)
    result = run_scenario(bundle.directory, settings, gui=False)
    assert len(result.signal_trace) == 140
    assert all(row.policy_action is None for row in result.signal_trace)
    clears = [e for e in result.events if e["event"] == "cleared"]
    assert len(clears) == 4 * probability
    if probability:
        assert any(row.priority_action is not None and row.ordinary_action != row.priority_action
                   for row in result.signal_trace)
        after = [row for row in result.signal_trace if row.start_s > clears[-1]["time_s"]]
        assert {row.green_action for row in after} >= {0, 1, 2, 3}
    else:
        groups = [(key, len(list(rows))) for key, rows in groupby(
            result.signal_trace, key=lambda row: (row.stage.value, row.green_action))]
        expected = []
        for action, seconds in zip(settings.fixed_time.sequence, settings.fixed_time.green_seconds):
            expected.extend([(("green", action), seconds), (("yellow", None), 2), (("all_red", None), 1)])
        assert groups[:12] == expected
        other = run_scenario(bundle.directory, settings, policy=lambda state: 0, gui=False)
        assert len(other.signal_trace) == len(result.signal_trace)
        monkeypatch.setattr(sys, "argv", ["main", "fixed-time", "--scenario", str(bundle.directory), "--no-gui",
                                         "--output", str(tmp_path / "records")])
        assert main() == 0
        record, = (tmp_path / "records").glob("*.json")
        saved = json.loads(record.read_text())
        assert saved["status"] == "complete" and len(saved["signal_trace"]) == 140
        assert saved["emergency_wait_vehicle_seconds"] is None
        assert saved["route_sha256"] == bundle.metadata["route_sha256"]
