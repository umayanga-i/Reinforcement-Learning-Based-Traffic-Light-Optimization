"""Known snapshots exercise the complete feature and physical reward contracts."""
from dataclasses import replace

import numpy as np
import pytest

from traffic_control.config import load_settings
from traffic_control.emergency_priority import Detection, InboundVehicle, VehicleSnapshot
from traffic_control.observation import FEATURE_NAMES, STATE_DIM, StateEncoder
from traffic_control.reward import IntervalReward, WaitingLedger
from traffic_control.signal_safety import SignalState, Stage


def snapshot(inbound=None, approaching=None):
    return VehicleSnapshot(set(), approaching or {}, {}, {}, set(), set(), set(), inbound or {})


def test_legacy_occupancy_groups_and_bin_boundaries():
    settings = load_settings()
    bins_m = [0, 7, 14, 21, 28, 40, 60, 100, 160, 400, 750]
    vehicles = {
        f"w{i}": InboundVehicle("W2TL_0", "W2TL", distance_m, 6, False)
        for i, distance_m in enumerate(bins_m)
    }
    vehicles["south_left"] = InboundVehicle("S2TL_3", "S2TL", 6.999, 6, True)
    state = StateEncoder(settings).encode(snapshot(vehicles), SignalState(), 0, [0] * 4, {})
    assert len(FEATURE_NAMES) == len(set(FEATURE_NAMES)) == STATE_DIM == 153
    assert state.shape == (153,) and state.dtype == np.float32
    np.testing.assert_array_equal(np.flatnonzero(state[:80]), [*range(10), 70])
    assert state[144] == 1 and state[84:144].sum() == 0
    assert state[148:].sum() == 0


def test_emergency_features_separate_right_through_and_intended_left():
    settings = load_settings()
    settings = replace(settings, observation=replace(settings.observation, emergency_range_metres=150))
    vehicles = {
        "right1": InboundVehicle("W2TL_0", "W2TL", 30, 0, True),
        "right2": InboundVehicle("W2TL_0", "W2TL", 15, 0.1, True),
        "through": InboundVehicle("W2TL_1", "W2TL", 150, 0, True),
        "left": InboundVehicle("W2TL_2", "W2TL", 75, 0, True),
        "outside": InboundVehicle("N2TL_3", "N2TL", 151, 0, True),
        "ordinary": InboundVehicle("S2TL_1", "S2TL", 10, 0, False),
    }
    approaching = {
        "right1": Detection("W2TL", "TL2S", 2, 30),
        "right2": Detection("W2TL", "TL2S", 2, 15),
        "through": Detection("W2TL", "TL2E", 2, 150),
        "left": Detection("W2TL", "TL2N", 3, 75),
        "outside": Detection("N2TL", "TL2E", 1, 151),
    }
    traffic = snapshot(vehicles, approaching)
    signal = SignalState(Stage.GREEN, 2, 5)
    state = StateEncoder(settings).encode(traffic, signal, 20, [2, 0, 0, 8],
                                          {"right1": 6, "right2": 120, "left": 30})
    np.testing.assert_allclose(state[80:84], [1/30, 0, 1/30, 3/30])
    np.testing.assert_allclose(state[84:99], [
        1, .5, .9, 1, 0,      # W right, two EVs, active green
        1, .25, 0, 0, 0,     # W through at the edge of the detection zone
        1, .25, .5, .5, 1,   # W left waiting red while still in a general lane
    ])
    assert state[99:144].sum() == 0
    np.testing.assert_allclose(state[144:], [0, 0, 1, 0, .25, 18/180, 20/180, 0, 12/180])
    yellow = StateEncoder(settings).encode(traffic, SignalState(Stage.YELLOW, 2, 19), 20, [0]*4, {})
    assert yellow[88] == yellow[93] == 0
    all_red = StateEncoder(settings).encode(traffic, SignalState(Stage.ALL_RED, 2, 19), 20, [0]*4, {})
    assert all_red[88] == all_red[93] == all_red[98] == 1
    assert all_red[144:149].sum() == 0


def test_queue_and_red_age_clipping_and_custom_scales():
    settings = load_settings()
    settings = replace(settings, observation=replace(settings.observation, queue_scale_vehicles=1))
    traffic = snapshot({str(i): InboundVehicle("E2TL_0", "E2TL", 0, 0, False) for i in range(3)})
    state = StateEncoder(settings).encode(traffic, SignalState(), 360, [0]*4, {})
    assert np.all((0 <= state) & (state <= 1))
    assert state[81] == state[148] == 1
    np.testing.assert_array_equal(state[149:], [0, 1, 1, 1])


def test_exit_never_refunds_wait_and_interval_penalty_uses_average_queue_exposure():
    settings = load_settings()
    ledger = WaitingLedger(settings.reward)
    ordinary = InboundVehicle("N2TL_0", "N2TL", 30, 0.099, False)
    emergency = InboundVehicle("E2TL_0", "E2TL", 20, 0, True)
    first = ledger.measure(snapshot({"n": ordinary, "e": emergency}))
    second = ledger.measure(snapshot({"e": emergency, "moving": replace(ordinary, speed_mps=0.1)}))
    third = ledger.measure(snapshot())
    assert (first.normal_wait_vehicle_seconds, first.emergency_wait_vehicle_seconds) == (1, 1)
    assert first.emergency_penalty == 5 * first.normal_penalty
    assert first.utility == pytest.approx(-0.62)
    assert second.utility == pytest.approx(-0.51)
    assert third.utility == 0
    assert ledger.stopped_seconds == {"n": 1, "e": 2}
    interval = IntervalReward()
    for tick in (first, second, third):
        interval.add(tick, 0.5)
    assert interval.average_queue_vehicles == 1
    assert interval.queued_vehicle_seconds == 3
    assert interval.discounted_return == pytest.approx(-0.62 - .5 * .51)
    assert interval.normal_wait_vehicle_seconds == 1 and interval.emergency_wait_vehicle_seconds == 2


def test_policy_sees_emergency_before_preemption():
    settings = load_settings()
    distance_m = 375
    assert distance_m > settings.emergency.detection_metres
    traffic = snapshot({"ev": InboundVehicle("W2TL_3", "W2TL", distance_m, 10, True)},
                       {"ev": Detection("W2TL", "TL2N", 3, distance_m)})
    state = StateEncoder(settings).encode(traffic, SignalState(), 10, [0]*4, {})
    np.testing.assert_allclose(state[94:99], [1, .25, .5, 0, 0])
