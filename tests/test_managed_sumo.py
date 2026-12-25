"""Real headless traces against the unmodified intersection and deterministic trips."""
from contextlib import contextmanager
from dataclasses import replace
from xml.etree import ElementTree as ET

import pytest

from traffic_control.config import ROOT, Signal, load_settings
from traffic_control.signal_safety import SignalManager, Stage
from traffic_control.simulator import find_sumo, sumo_session


@contextmanager
def episode(tmp, cars=(), timing=Signal(3, 50, 2, 2), **priority):
    try:
        find_sumo(False)
    except FileNotFoundError:
        pytest.skip("Headless SUMO is unavailable")
    settings = load_settings()
    intersection = ROOT / "intersection"
    original = ET.parse(intersection / "episode_routes.rou.xml")
    root = ET.Element("routes")
    car = original.find("vType")
    car.set("speedFactor", "normc(1,0,1,1)")
    root.append(car)
    ET.SubElement(root, "vType", {**car.attrib, "id": "emergency_vehicle"})
    root.extend(original.findall("route"))
    left_turns = {"N_E", "S_W", "E_S", "W_N"}
    for name, route, depart, pos in cars:
        ET.SubElement(root, "vehicle", id=name, route=route, depart=str(depart),
                      type="standard_car" if name.startswith("normal") else "emergency_vehicle",
                      departPos=str(pos), departLane="3" if route in left_turns else "0", departSpeed="8")
    path = tmp / "input.rou.xml"
    ET.ElementTree(root).write(path)
    with sumo_session(False, 15, path) as connection:
        yield SignalManager(connection, timing, replace(settings.emergency, **priority))


def events(manager, kind):
    return [e for e in manager.events if e["event"] == kind]


def test_all_ordered_transfers_holds_and_maximum(tmp_path):
    # Euler circuit through all 12 distinct ordered transfers.
    walk = [0, 1, 2, 3, 1, 3, 0, 2, 1, 0, 3, 2, 0]
    assert len(set(zip(walk, walk[1:]))) == 12
    with episode(tmp_path, timing=Signal(3, 8, 2, 3)) as manager:
        for source, target in zip(walk, walk[1:]):
            start = manager.state.since_s
            manager.step(source)
            assert manager.green == source
            while manager.green != target:
                manager.step(target)
                assert manager.time_s - start <= 10
            changes = events(manager, "transition")[-3:]
            assert [(e["stage"], e["time_s"]-start) for e in changes] == [
                ("yellow", 3), ("all_red", 5), ("green", 8)]
            green = changes[-1]["signal_state"]
            active = {index for index, color in enumerate(green) if color == "G"}
            assert not any(manager.plan.foes[index] & active for index in active)
        start = manager.state.since_s
        while manager.green == 0:
            manager.step(0)
        assert manager.state.since_s - start == 8
        for _ in range(5):
            manager.step(0)
        assert manager.green != 0 and manager.green is not None
        manager.finish()


@pytest.mark.parametrize("route,action", [
    ("N_W",0), ("N_S",0), ("N_E",1), ("S_E",0), ("S_N",0), ("S_W",1),
    ("E_N",2), ("E_W",2), ("E_S",3), ("W_S",2), ("W_E",2), ("W_N",3)])
def test_each_intended_movement_clears_and_recovers(tmp_path, route, action):
    with episode(tmp_path, [("ev",route,0,680)]) as manager:
        for _ in range(44):
            manager.step(0)
        manager.finish()
        detection, = events(manager, "detected")
        assert detection["compatible"] == (action == 0)
        assert detection["action"] == action and 0 <= detection["distance_m"] <= 150
        grant, = events(manager, "grant")
        assert grant["action"] == action
        assert events(manager, "cleared")[0]["time_s"] > grant["time_s"]
        assert events(manager, "release")[0]["reason"] == "cleared"
        assert manager.green == 0
        if action == 0:
            assert not events(manager, "transition")


@pytest.mark.parametrize("departure,stage", [(3, Stage.YELLOW), (5, Stage.ALL_RED)])
def test_arrival_during_clearance(tmp_path, departure, stage):
    with episode(tmp_path, [("ev","W_N",departure,680)]) as manager:
        while manager.time_s < departure + 1:
            manager.step(2)
        assert manager.stage == stage
        for _ in range(34):
            manager.step(2)
        assert events(manager,"detected")[0]["time_s"] == departure + 1
        assert events(manager,"grant")[0]["time_s"] == 7
        assert events(manager,"cleared")
        assert manager.green == 2


def test_compatible_batch_then_conflicting_request(tmp_path):
    cars = [("a","N_E",0,675), ("b","S_W",0,675), ("c","W_E",0,650)]
    with episode(tmp_path, cars) as manager:
        for _ in range(48):
            manager.step(3)
        grants = events(manager,"grant")
        assert [e["vehicle"] for e in grants] == ["a","b","c"]
        assert grants[0]["time_s"] == grants[1]["time_s"] < grants[2]["time_s"]
        assert {e["vehicle"] for e in events(manager,"cleared")} == {"a","b","c"}
        assert manager.green == 3


def test_normal_demand_overrides_continuous_priority(tmp_path):
    cars = [("ev","N_S",0,620), ("normal_e","E_W",0,620)]
    with episode(tmp_path, cars, max_red_seconds=4) as manager:
        for _ in range(12):
            manager.step(0)
        assert events(manager,"normal_service")[0]["action"] == 2
        assert events(manager,"release")[0]["reason"] == "normal_service"
        assert events(manager,"grant")[0]["action"] == 0


def test_timeout_removal_and_episode_end(tmp_path):
    with episode(tmp_path, [("a","N_S",0,610), ("b","W_E",0,601)], max_hold_seconds=2) as manager:
        for _ in range(4):
            manager.step(0)
        assert events(manager,"release")[0]["reason"] == "hold_limit"
        manager.connection.vehicle.remove("a")
        manager.step(0)
        manager.finish()
        # SUMO lists a vaporized vehicle among arrived IDs. It has no observed crossing.
        assert events(manager,"arrived_without_clearance")[0]["vehicle"] == "a"
        assert not events(manager, "cleared")
        assert events(manager,"unfinished")[0]["vehicle"] == "b"
        assert events(manager,"finished")[0]["stage"] == "yellow"


def test_maximum_green_ends_compatible_priority(tmp_path):
    with episode(tmp_path, [("ev", "N_S", 0, 610)], timing=Signal(3, 5, 2, 2)) as manager:
        for _ in range(10):
            manager.step(0)
        assert events(manager, "grant")[0]["time_s"] == 1
        release, = events(manager, "release")
        assert (release["time_s"], release["reason"]) == (5, "maximum_green")
        assert [(e["time_s"], e["stage"]) for e in events(manager, "transition")] == [
            (5, "yellow"), (7, "all_red"), (9, "green")]
        assert manager.green == 1
        manager.finish()


def test_batch_limit_reserves_normal_service_after_current_batch(tmp_path):
    cars = [("ev", "N_S", 0, 685), ("normal_w", "W_N", 0, 675), ("ev_next", "E_W", 3, 665)]
    with episode(tmp_path, cars, max_consecutive_grants=1) as manager:
        for _ in range(50):
            manager.step(0)
        reserved = events(manager, "normal_service_reserved")[0]
        first_clear = events(manager, "cleared")[0]
        service = events(manager, "normal_service")[0]
        next_grant = next(e for e in events(manager, "grant") if e["vehicle"] == "ev_next")
        assert first_clear["vehicle"] == "ev" and first_clear["time_s"] == reserved["time_s"]
        assert reserved["reason"] == "grant_limit"
        assert service["action"] == 3
        assert next_grant["time_s"] >= service["time_s"] + 3 + 2 + 2
        manager.finish()


def test_occupied_exit_rear_extends_all_red_until_clear(tmp_path):
    with episode(tmp_path, [("normal_n", "N_W", 0, 733)], timing=Signal(3, 50, 2, 1)) as manager:
        vehicles = manager.connection.vehicle
        for _ in range(9):
            manager.step(0)
            if (vehicles.getRoadID("normal_n") == "TL2W"
                    and vehicles.getLanePosition("normal_n") < vehicles.getLength("normal_n")):
                vehicles.setSpeed("normal_n", 0)
                break
        else:
            pytest.fail("No snapshot of the vehicle straddling the outgoing boundary")
        for _ in range(6):
            manager.step(2)
        assert manager.stage == Stage.ALL_RED
        assert len(events(manager, "clearance_extended")) == 1
        vehicles.setSpeed("normal_n", -1)
        for _ in range(12):
            manager.step(2)
            assert not manager.connection.simulation.getCollidingVehiclesIDList()
            if manager.green == 2:
                break
        assert manager.green == 2
        assert events(manager, "transition")[-1]["previous_duration_s"] > 1
        manager.finish()


def test_occupied_internal_lane_times_out_in_all_red(tmp_path):
    with episode(tmp_path, [("normal_n", "N_S", 0, 735)], timing=Signal(3, 50, 2, 1, 3)) as manager:
        vehicles = manager.connection.vehicle
        for _ in range(9):
            manager.step(0)
            if vehicles.getLaneID("normal_n") in manager.plan.internal_lanes:
                vehicles.setSpeed("normal_n", 0)
                break
        else:
            pytest.fail("Vehicle did not enter an internal lane")
        with pytest.raises(RuntimeError, match="remained occupied"):
            for _ in range(10):
                manager.step(2)
        assert manager.closed and manager.stage == Stage.ALL_RED
        assert manager.connection.trafficlight.getRedYellowGreenState("TL") == "r" * 20
        failure, = events(manager, "failed")
        assert failure["time_s"] - manager.state.since_s == 4
        assert all(e["stage"] != "green" for e in events(manager, "transition"))


def test_startup_rejects_controlled_link_mismatch_before_writing(monkeypatch):
    try:
        find_sumo(False)
    except FileNotFoundError:
        pytest.skip("Headless SUMO is unavailable")
    with sumo_session(False, 15) as connection:
        tls = connection.trafficlight
        live = tls.getControlledLinks("TL")
        monkeypatch.setattr(tls, "getControlledLinks", lambda _: [live[1], live[0], *live[2:]])
        settings = load_settings()
        with pytest.raises(ValueError, match="controlled links"):
            SignalManager(connection, settings.signal, settings.emergency)
        assert tls.getProgram("TL") == "0"


def test_live_clock_mismatch_stops_control(tmp_path):
    with episode(tmp_path) as manager:
        manager.connection.simulationStep()  # Fault injection for a second clock owner.
        with pytest.raises(RuntimeError, match="simulation clock"):
            manager.step(0)
        assert manager.closed and not events(manager, "transition")
        assert events(manager, "failed")


def test_dqn_episode_attributes_emergency_override_to_policy_request(tmp_path):
    from traffic_control.dqn import DQN
    from traffic_control.episode import run_dqn_episode
    from traffic_control.seeding import RunSeeds

    cars = [("normal_n", "N_S", 0, 680), ("ev", "W_N", 5, 650)]
    with episode(tmp_path, cars, max_hold_seconds=3) as manager:
        settings = load_settings()
        settings = replace(settings, signal=manager.timing, emergency=manager.priority.settings,
                           training=replace(settings.training, decision_seconds=3, hidden_widths=(8,),
                                            batch_size=2, warmup=2))
        agent = DQN(settings, RunSeeds.derive(15, 0, 0))
        output = agent.online.layers[-1]
        kernel, bias = output.get_weights()
        bias[0] = 5
        output.set_weights([kernel, bias])
        states = []

        def policy(state):
            states.append(state)
            return agent.choose_action(state)

        result = run_dqn_episode(manager, settings, 33, policy)
        overrides = [row for row in result.signal_trace if row.priority_action == 3]
        assert overrides and all(row.policy_action is None for row in overrides)
        assert all(row.ordinary_action == 0 for row in overrides)
        assert any(row.green_action == 3 and row.target_action == 3 for row in overrides)
        assert result.forced_prefix.elapsed_s == 3
        assert result.intervals[0].start_s == 3
        assert result.intervals[0].transition.elapsed_s > settings.training.decision_seconds
        assert any(state[94] == 1 for state in states)  # W left at a decision after its hold expired
        assert len(states) == len(result.intervals)
        assert [row.start_s for row in result.signal_trace if row.policy_action is not None] == [
            interval.start_s for interval in result.intervals]
        assert sum(interval.transition.elapsed_s for interval in result.intervals) + 3 == 33
        discount = settings.training.discount_per_second
        assert result.episode_reward.discounted_return == pytest.approx(
            result.forced_prefix.discounted_return + sum(
                discount ** interval.start_s * interval.transition.discounted_return
                for interval in result.intervals))
        assert result.intervals[-1].transition.terminal and manager.closed
        for interval in result.intervals:
            assert interval.transition.requested_action == 0
            agent.replay.append(interval.transition)
        assert agent.learn() is not None
        print(f"SUMO DQN smoke ran {manager.time_s} s, {len(result.intervals)} decisions, "
              f"{len(overrides)} west-left priority ticks and one replay update")


@pytest.mark.parametrize("horizon_s", [2, 4])
def test_dqn_horizon_during_forced_prefix_or_yellow(tmp_path, horizon_s):
    from traffic_control.episode import run_dqn_episode

    with episode(tmp_path) as manager:
        settings = replace(load_settings(), signal=manager.timing, emergency=manager.priority.settings)
        result = run_dqn_episode(manager, settings, horizon_s, lambda _: 2)
        assert manager.closed and manager.time_s == horizon_s
        if horizon_s == 2:
            assert result.intervals == ()
            assert result.forced_prefix.elapsed_s == 2
        else:
            interval, = result.intervals
            assert manager.stage == Stage.YELLOW
            assert interval.start_s == 3
            assert interval.transition.elapsed_s == 1 and interval.transition.terminal
            assert interval.transition.requested_action == 2
            assert result.forced_prefix.elapsed_s == 3
