"""Load generated vehicles into the real headless simulator."""

from dataclasses import replace
from uuid import uuid4

import pytest
import traci

from traffic_control.config import ROOT, SCENARIO_CELLS, load_settings
from traffic_control.scenario_generator import EMERGENCY_TYPE, NORMAL_TYPE, load_scenario, prepare_scenario
from traffic_control.simulator import find_sumo


@pytest.mark.parametrize("demand,distribution", SCENARIO_CELLS)
def test_generated_vehicle_types_through_traci(tmp_path, demand, distribution):
    try:
        executable = find_sumo(gui=False)
    except FileNotFoundError:
        pytest.skip("Headless SUMO is unavailable")
    settings = load_settings()
    scenario = replace(settings.scenario, low=18, moderate=24, high=30, demand_seconds=70,
                       arrival_distribution="uniform", emergency_probability=0.5)
    artifact = prepare_scenario(scenario, settings.seeds, "testing", demand, distribution, 0, tmp_path)
    shared = load_scenario(artifact.directory)
    expected = {row["id"]: row for row in shared.metadata["vehicles"]}
    label = uuid4().hex
    traci.start([str(executable), "-c", str(ROOT / "intersection" / "sumo_config.sumocfg"),
                 "--route-files", str(shared.route_file), "--seed", str(shared.metadata["sumo_seed"]),
                 "--no-step-log", "true"], label=label, doSwitch=False)
    connection = traci.getConnection(label)
    observed = {}
    try:
        for _ in range(130):
            connection.simulationStep()
            for vehicle_id in connection.simulation.getDepartedIDList():
                type_id = connection.vehicle.getTypeID(vehicle_id)
                observed[vehicle_id] = type_id
                assert connection.vehicle.getVehicleClass(vehicle_id) == "passenger"
                assert connection.vehicle.getSpeedFactor(vehicle_id) == 1
                row = expected[vehicle_id]
                assert connection.vehicle.getRoute(vehicle_id) == (f"{row['origin']}2TL", f"TL2{row['destination']}")
            if len(observed) == len(expected):
                break
    finally:
        connection.close()
    assert observed == {vehicle_id: row["type"] for vehicle_id, row in expected.items()}
    assert set(observed.values()) == {NORMAL_TYPE, EMERGENCY_TYPE}
