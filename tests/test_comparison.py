from dataclasses import asdict, replace
import csv
import json
from types import SimpleNamespace

import pytest

from traffic_control import comparison
from traffic_control.config import ROOT, load_settings
from traffic_control.episode import EpisodeResult
from traffic_control.reward import IntervalReward


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    settings = load_settings(ROOT / "configs/smoke_training")
    model = tmp_path / "model"
    model.mkdir()
    (model / "metadata.json").write_text(json.dumps({"scenario_seeds": asdict(settings.seeds)}))
    monkeypatch.setattr(comparison.DQN, "load", lambda *_: SimpleNamespace(choose_action=lambda _: 0))
    monkeypatch.setattr(comparison, "weight_digest", lambda _: "frozen")
    return settings, model, tmp_path / "output"


def empty_episode():
    return EpisodeResult((), IntervalReward(), IntervalReward(120), (), {}, (), set(), set(), {}, {}, {}, {}, {})


def test_full_plan_resume_and_identity(experiment, monkeypatch):
    calls = []

    def simulate(directory, settings, policy):
        calls.append((directory, policy is None))
        if len(calls) == 2:
            raise RuntimeError("interrupted")
        return empty_episode()

    monkeypatch.setattr(comparison, "run_scenario", simulate)
    with pytest.raises(RuntimeError):
        comparison.evaluate(*experiment)
    assert "interrupted" in (experiment[2] / "failures.jsonl").read_text()
    path = comparison.evaluate(*experiment)
    comparison.evaluate(*experiment)
    rows = list(csv.DictReader(path.open()))
    assert len(calls) == 121 and len(rows) == len({r["run_id"] for r in rows}) == 120
    assert len({r["seed"] for r in rows}) == 60
    calls.pop(1)
    for i in range(0, 120, 2):
        fixed, dqn = rows[i:i+2]
        assert calls[i] == (calls[i+1][0], True) and not calls[i+1][1]
        assert fixed["controller"] == "fixed-time" and dqn["controller"] == "dqn"
        for field in ("pair_id", "sumo_seed", "route_sha256", "network_sha256", "configuration_sha256"):
            assert fixed[field] == dqn[field]
    assert json.loads((path.parent / "status.json").read_text())["runs"] == 120


def test_reject_route_change_before_second_controller(experiment, monkeypatch):
    def mutate(directory, settings, policy):
        assert policy is None
        (directory / "scenario.rou.xml").write_text("changed")
        return empty_episode()

    monkeypatch.setattr(comparison, "run_scenario", mutate)
    with pytest.raises(ValueError, match="checksum"):
        comparison.evaluate(*experiment, runs=1)
    assert not (experiment[2] / "runs.csv").exists()


def test_copied_bundle_blocks_seed_reuse(experiment):
    settings, model, output = experiment
    shifted = replace(settings.seeds, training=400000, testing=settings.seeds.training)
    with pytest.raises(ValueError, match="reuse.*training"):
        comparison.evaluate(replace(settings, seeds=shifted), model, output, runs=1)
    (model / "metadata.json").write_text("{}")
    with pytest.raises(ValueError, match="provenance"):
        comparison.evaluate(settings, model, output, runs=1)


def test_resume_rejects_edited_summary(experiment, monkeypatch):
    monkeypatch.setattr(comparison, "run_scenario", lambda *a, **kw: empty_episode())
    comparison.evaluate(*experiment, runs=1)
    record = next(experiment[2].glob("*/dqn/complete.json"))
    data = json.loads(record.read_text())
    assert list(data["files"]) == sorted(data["files"])
    data["row"]["overall_arrived"] = 999
    record.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="summary changed"):
        comparison.evaluate(*experiment, runs=1)
