import random
import shutil
import sysconfig

import numpy as np
import pytest

from traffic_control.config import ROOT, load_settings
from traffic_control.seeding import RunSeeds
from traffic_control.simulator import SUMO_VERSION, find_sumo


def test_defaults_outside_repository(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    settings = load_settings()
    assert settings.scenario.emergency_probability == 0.005
    assert settings.testing.seeds_per_scenario == 10
    assert settings.signal.all_red_seconds > 0
    assert settings.reward.emergency_wait > settings.reward.normal_wait


def test_phase04_config_directory_loads_with_new_defaults(tmp_path):
    directory = shutil.copytree(ROOT / "configs", tmp_path / "configs")
    (directory / "observation.ini").unlink()
    training = directory / "training.ini"
    training.write_text(training.read_text().replace("decision_seconds = 10\n", ""))
    reward = directory / "reward.ini"
    reward.write_text(reward.read_text().replace("_vehicle_seconds", ""))
    assert load_settings(directory) == load_settings()


@pytest.mark.parametrize("section,old,new", [
    ("scenario", "0.005", "nan"),
    ("scenario", "0.005", "1.01"),
    ("scenario", "0.4,0.1,0.4,0.1", "0.3,0.2"),
    ("scenario", "arrival_distribution = weibull", "arrival_distribution = invalid"),
    ("scenario", "destination_weights_n = 0,1,1,1", "destination_weights_n = 1,1,1,1"),
    ("scenario", "destination_weights_n = 0,1,1,1", "destination_weights_n = 0,0,0,0"),
    ("signal", "min_green_seconds = 10", "min_green_seconds = 61"),
    ("signal", "yellow_seconds = 4", "yellow_seconds = 0"),
    ("reward", "emergency_wait = 5", "emergency_wait = 1"),
    ("reward", "queue_scale_vehicle_seconds = 100", "queue_scale_vehicle_seconds = 0"),
    ("observation", "emergency_count_scale = 4", "emergency_count_scale = 1"),
    ("seeds", "testing = 200000", "testing = 130000"),
    ("seeds", "testing_count = 60000", "testing_count = 59"),
    ("training", "warmup = 600", "warmup = 1"),
    ("training", "decision_seconds = 10", "decision_seconds = 0"),
    ("smoke", "gui = false", "gui = perhaps"),
    ("smoke", "steps = 70", "typo = 70"),
])
def test_invalid_settings(tmp_path, section, old, new):
    directory = shutil.copytree(ROOT / "configs", tmp_path / "configs")
    path = directory / f"{section}.ini"
    path.write_text(path.read_text().replace(old, new))
    with pytest.raises(ValueError):
        load_settings(directory)


def test_repeatable_seeds():
    seeds = RunSeeds.derive(456, 1, 2)
    def sample():
        local = seeds.apply()
        return random.random(), np.random.rand(), local.random()
    assert sample() == sample()
    assert seeds == RunSeeds.derive(456, 1, 2)
    assert seeds.sumo != RunSeeds.derive(456, 1, 3).sumo


def test_sumo_requirements_match_server():
    pins = (ROOT / "requirements.txt").read_text().splitlines()
    for package in ("eclipse-sumo", "sumo-data", "traci", "sumolib"):
        assert f"{package}=={SUMO_VERSION}" in pins


def test_sumo_discovery(tmp_path, monkeypatch):
    import os
    scripts = tmp_path / "venv" / "bin"
    scripts.mkdir(parents=True)
    monkeypatch.setattr(sysconfig, "get_path", lambda name: str(scripts))
    binary = tmp_path / "bin" / ("sumo.exe" if os.name == "nt" else "sumo")
    binary.parent.mkdir()
    binary.touch()
    binary.chmod(0o755)
    monkeypatch.setenv("SUMO_HOME", str(tmp_path))
    monkeypatch.setenv("PATH", "")
    assert find_sumo(False) == binary
    monkeypatch.delenv("SUMO_HOME")
    monkeypatch.setenv("PATH", str(binary.parent))
    assert find_sumo(False) == binary
    packaged = scripts / binary.name
    shutil.copy(binary, packaged)
    assert find_sumo(False) == packaged
    monkeypatch.setenv("SUMO_HOME", str(tmp_path))
    assert find_sumo(False) == binary
    with pytest.raises(FileNotFoundError):
        find_sumo(True)


def test_resource_discovery(tmp_path, monkeypatch):
    from traffic_control.simulator import find_sumo_home

    monkeypatch.delenv("SUMO_HOME", raising=False)
    executable = tmp_path / "bin" / "sumo"
    resources = tmp_path / "share" / "sumo"
    (resources / "data").mkdir(parents=True)
    assert find_sumo_home(executable) == resources
    monkeypatch.setenv("SUMO_HOME", str(tmp_path))
    (tmp_path / "data").mkdir()
    assert find_sumo_home(executable) == tmp_path


@pytest.mark.parametrize("probability", ["0", "1"])
def test_probability_boundaries(tmp_path, probability):
    directory = shutil.copytree(ROOT / "configs", tmp_path / "configs")
    path = directory / "scenario.ini"
    path.write_text(path.read_text().replace("0.005", probability))
    assert load_settings(directory).scenario.emergency_probability == float(probability)
