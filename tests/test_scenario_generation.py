"""Check generated scenario inputs without launching SUMO."""

import hashlib
from collections import Counter
from dataclasses import replace
from xml.etree import ElementTree as ET

import pytest

from traffic_control.config import ROOT, SCENARIO_CELLS, SEED_SPLITS, load_settings
from traffic_control.scenario_generator import EMERGENCY_TYPE, NORMAL_TYPE, load_scenario, prepare_scenario


@pytest.fixture
def settings():
    return load_settings()


@pytest.mark.parametrize("demand,distribution", SCENARIO_CELLS)
def test_original_routes_lanes_and_counts(settings, tmp_path, demand, distribution):
    scenario = prepare_scenario(settings.scenario, settings.seeds, "testing", demand, distribution, 0, tmp_path)
    root = ET.parse(scenario.route_file)
    network = ET.parse(ROOT / "intersection" / "environment.net.xml")
    legacy = ET.parse(ROOT / "intersection" / "episode_routes.rou.xml")
    routes = {route.attrib["id"]: route.attrib["edges"] for route in root.findall("route")}
    assert routes == {route.attrib["id"]: route.attrib["edges"] for route in legacy.findall("route")}
    legal = {
        (link.attrib["from"], link.attrib["to"], link.attrib["fromLane"])
        for link in network.findall("connection") if link.get("tl") == "TL"
    }
    rows = root.findall("vehicle")
    manifest = scenario.metadata["vehicles"]
    assert len(rows) == getattr(settings.scenario, demand)
    assert len({row.get("id") for row in rows}) == len(rows)
    times = [int(row.attrib["depart"]) for row in rows]
    assert times == sorted(times)
    for row, vehicle in zip(rows, manifest, strict=True):
        origin, destination = routes[vehicle["route"]].split()
        assert (origin, destination, row.attrib["departLane"]) in legal
        assert row.attrib == {
            "id": vehicle["id"], "route": vehicle["route"], "type": vehicle["type"],
            "depart": str(vehicle["depart_seconds"]), "departLane": str(vehicle["depart_lane"]),
            "departSpeed": str(vehicle["depart_speed_mps"]),
        }
        assert vehicle["route"] == f"{vehicle['origin']}_{vehicle['destination']}"
        assert 0 <= vehicle["depart_seconds"] < settings.scenario.demand_seconds
    expected = Counter(row.attrib["type"] for row in rows)
    assert scenario.metadata["counts"] == {
        "total": len(rows), "normal": expected[NORMAL_TYPE], "emergency": expected[EMERGENCY_TYPE],
    }
    assert scenario.metadata["seed"] == scenario.metadata["sumo_seed"]
    assert scenario.metadata["configuration"]["emergency_probability"] == 0.005
    assert scenario.metadata["horizon_seconds"] == (
        settings.scenario.demand_seconds + settings.scenario.clearance_seconds
    )
    assert hashlib.sha256(scenario.route_file.read_bytes()).hexdigest() == scenario.metadata["route_sha256"]


def test_reproducible_bytes_and_reuse(settings, tmp_path, monkeypatch):
    import traffic_control.scenario_generator as generator

    args = (settings.scenario, settings.seeds, "validation", "low", "asymmetric", 0)
    first = prepare_scenario(*args, tmp_path / "first")
    second = prepare_scenario(*args, tmp_path / "second")
    different = prepare_scenario(*args[:-1], 1, tmp_path / "first")
    assert first.route_file.read_bytes() == second.route_file.read_bytes()
    assert first.route_file.read_bytes() != different.route_file.read_bytes()
    assert (first.directory / "metadata.json").read_bytes() == (second.directory / "metadata.json").read_bytes()
    timestamp = first.route_file.stat().st_mtime_ns

    def reject_regeneration(*args):
        pytest.fail("Existing scenario was regenerated")

    monkeypatch.setattr(generator, "_generate_vehicles", reject_regeneration)
    assert prepare_scenario(*args, tmp_path / "first") == load_scenario(first.directory) == first
    assert first.route_file.stat().st_mtime_ns == timestamp
    first.route_file.write_bytes(first.route_file.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="checksum"):
        load_scenario(first.directory)
    with pytest.raises(ValueError, match="checksum"):
        prepare_scenario(*args, tmp_path / "first")


def test_probability_endpoints_and_independent_stream(settings, tmp_path):
    cohorts = []
    for probability in (0.0, 0.005, 0.5, 1.0):
        config = replace(settings.scenario, emergency_probability=probability)
        artifact = prepare_scenario(config, settings.seeds, "testing", "low", "symmetric", 0, tmp_path)
        cohorts.append(artifact.metadata["vehicles"])
        types = [element.attrib.copy() for element in ET.parse(artifact.route_file).findall("vType")]
        assert [entry.pop("id") for entry in types] == [NORMAL_TYPE, EMERGENCY_TYPE]
        assert types[0] == types[1] and types[0]["vClass"] == "passenger"
        assert not ET.parse(artifact.route_file).findall(".//param")

    memberships = [{v["id"] for v in group if v["type"] == EMERGENCY_TYPE} for group in cohorts]
    assert not memberships[0]
    assert 0 < len(memberships[1]) < 20
    assert 150 < len(memberships[2]) < 350
    assert len(memberships[3]) == settings.scenario.low
    assert all(left < right for left, right in zip(memberships, memberships[1:]))
    physical_inputs = [[{k: v for k, v in row.items() if k != "type"} for row in group] for group in cohorts]
    assert all(cohort == physical_inputs[0] for cohort in physical_inputs)


@pytest.mark.parametrize("distribution", ["symmetric", "asymmetric"])
def test_approach_probabilities(settings, tmp_path, distribution):
    config = replace(settings.scenario, high=3000, emergency_probability=0.5)
    artifact = prepare_scenario(config, settings.seeds, "training", "high", distribution, 0, tmp_path)
    vehicles = artifact.metadata["vehicles"]
    for selection in (vehicles, [v for v in vehicles if v["type"] == EMERGENCY_TYPE]):
        by_arm = Counter(row["origin"] for row in selection)
        for arm, expected in zip("NESW", getattr(config, distribution), strict=True):
            assert abs(by_arm[arm] / len(selection) - expected) < 0.045


def test_destination_and_movement_weights(settings, tmp_path):
    config = replace(settings.scenario, movement_probabilities=(0.5, 0.5, 0),
                     destination_weights_n=(0, 1, 0, 1), departure_speed_mps=8.25)
    result = prepare_scenario(config, settings.seeds, "training", "low", "symmetric", 0, tmp_path)
    vehicles = result.metadata["vehicles"]
    north = [row for row in vehicles if row["origin"] == "N"]
    assert north and {row["destination"] for row in north} == {"W"}
    assert {row["movement"] for row in vehicles} == {"r", "s"}
    assert {row["depart_speed_mps"] for row in vehicles} == {8.25}


@pytest.mark.parametrize("count", [0, 1, 30])
@pytest.mark.parametrize("arrival", ["uniform", "weibull"])
def test_short_demand_window_and_ties(settings, tmp_path, count, arrival):
    config = replace(settings.scenario, low=count, demand_seconds=1, arrival_distribution=arrival)
    result = prepare_scenario(config, settings.seeds, "validation", "low", "symmetric", 0, tmp_path)
    assert [row["depart_seconds"] for row in result.metadata["vehicles"]] == [0] * count
    assert [row["id"] for row in result.metadata["vehicles"]] == [f"vehicle_{i:06d}" for i in range(count)]
    if count <= 1:
        assert result.metadata["counts"]["emergency"] == 0


def test_seed_ranges(settings):
    seeds = settings.seeds
    seen = set()
    for split in SEED_SPLITS:
        block = {seeds.scenario_seed(split, *cell, i) for cell in SCENARIO_CELLS for i in range(10)}
        assert len(block) == 60 and not block & seen
        assert all(seed in seeds.range_for(split) for seed in block)
        seen.update(block)
    with pytest.raises(ValueError, match="outside"):
        seeds.scenario_seed("testing", "low", "symmetric", seeds.testing_count // len(SCENARIO_CELLS))
    with pytest.raises(ValueError, match="outside"):
        seeds.scenario_seed("training", "low", "symmetric", -1)


def test_rejects_excessive_departure_speed(settings, tmp_path):
    config = replace(settings.scenario, departure_speed_mps=20)
    with pytest.raises(ValueError, match="speed limit"):
        prepare_scenario(config, settings.seeds, "training", "low", "symmetric", 0, tmp_path)


def test_detect_manifest_only_corruption(settings, tmp_path):
    import json

    artifact = prepare_scenario(settings.scenario, settings.seeds, "testing", "low", "symmetric", 0, tmp_path)
    artifact.metadata["vehicles"][0]["depart_seconds"] += 1
    (artifact.directory / "metadata.json").write_text(json.dumps(artifact.metadata))
    with pytest.raises(ValueError, match="manifest"):
        load_scenario(artifact.directory)
