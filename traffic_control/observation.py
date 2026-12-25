"""Fixed-size emergency-aware state for the verified intersection."""
from bisect import bisect_right
from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from .config import ARMS, MOVEMENT_OFFSETS, Settings
from .emergency_priority import VehicleSnapshot
from .reward import STOPPED_SPEED_MPS
from .signal_plan import ACTION_COUNT, ACTION_ORDER
from .signal_safety import SignalState, Stage

STATE_VERSION = 2
OCCUPANCY_ARMS = ("W", "N", "E", "S")
DISTANCE_BOUNDARIES_M = (7, 14, 21, 28, 40, 60, 100, 160, 400)
MOVEMENTS = ("right", "through", "left")
EMERGENCY_FIELDS = ("present", "count", "nearest_proximity", "max_stopped_time", "stopped_at_red")
LANE_GROUPS = {
    f"{arm}2TL_{lane}": 2 * index + int(lane == 3)
    for index, arm in enumerate(OCCUPANCY_ARMS) for lane in range(4)
}
MOVEMENT_GROUPS = {
    (f"{arm}2TL", f"TL2{ARMS[(ARMS.index(arm) + offset) % len(ARMS)]}"): 3 * index + turn
    for index, arm in enumerate(OCCUPANCY_ARMS) for turn, offset in enumerate(MOVEMENT_OFFSETS.values())
}
APPROACH_INDEX = {f"{arm}2TL": i for i, arm in enumerate(ARMS)}
FEATURE_NAMES = (
    tuple(f"occupied_{arm}_{group}_{cell}" for arm in OCCUPANCY_ARMS
          for group in ("general", "left") for cell in range(10))
    + tuple(f"queue_{arm}" for arm in ARMS)
    + tuple(f"ev_{arm}_{movement}_{feature}" for arm in OCCUPANCY_ARMS
            for movement in MOVEMENTS for feature in EMERGENCY_FIELDS)
    + tuple(f"green_{action}" for action in ACTION_ORDER)
    + ("green_elapsed",)
    + tuple(f"red_age_{action}" for action in ACTION_ORDER)
)
STATE_DIM = len(FEATURE_NAMES)
QUEUE_START = 80
EMERGENCY_START = QUEUE_START + len(ARMS)
GREEN_START = EMERGENCY_START + len(MOVEMENT_GROUPS) * len(EMERGENCY_FIELDS)
ELAPSED_INDEX = GREEN_START + ACTION_COUNT
RED_AGE_START = ELAPSED_INDEX + 1
StateVector = NDArray[np.float32]


class StateEncoder:
    def __init__(self, settings: Settings):
        self.scales = settings.observation
        self.green_scale_seconds = settings.signal.max_green_seconds
        self.red_scale_seconds = settings.emergency.max_red_seconds
        self.range_m = self.scales.emergency_range_metres

    def encode(
        self, traffic: VehicleSnapshot, signal: SignalState, time_s: int,
        last_green_end_s: Sequence[int], stopped_seconds: Mapping[str, float],
    ) -> StateVector:
        """Encode the pre-step observation in the documented order."""
        state = np.zeros(STATE_DIM, dtype=np.float32)
        for vehicle in traffic.inbound.values():
            group = LANE_GROUPS[vehicle.lane]
            cell = bisect_right(DISTANCE_BOUNDARIES_M, vehicle.distance_m)
            state[10 * group + cell] = 1
            if vehicle.speed_mps < STOPPED_SPEED_MPS:
                state[QUEUE_START + APPROACH_INDEX[vehicle.approach]] += 1
        state[QUEUE_START:EMERGENCY_START] /= self.scales.queue_scale_vehicles

        for vehicle_id, movement in traffic.approaching.items():
            if movement.distance_m > self.range_m:
                continue
            group = MOVEMENT_GROUPS[movement.approach, movement.exit_edge]
            index = EMERGENCY_START + group * len(EMERGENCY_FIELDS)
            state[index] = 1
            state[index + 1] += 1
            proximity = 1 - movement.distance_m / self.range_m
            state[index + 2] = max(state[index + 2], proximity)
            wait = stopped_seconds.get(vehicle_id, 0.0) / self.scales.emergency_wait_scale_seconds
            state[index + 3] = max(state[index + 3], wait)
            red = signal.stage == Stage.ALL_RED or signal.action != movement.action
            if red and traffic.inbound[vehicle_id].speed_mps < STOPPED_SPEED_MPS:
                state[index + 4] = 1
        state[EMERGENCY_START + 1:GREEN_START:len(EMERGENCY_FIELDS)] /= self.scales.emergency_count_scale

        if signal.stage == Stage.GREEN:
            state[GREEN_START + signal.action] = 1
            state[ELAPSED_INDEX] = (time_s - signal.since_s) / self.green_scale_seconds
        for action, ended_s in enumerate(last_green_end_s):
            if signal.stage != Stage.GREEN or action != signal.action:
                state[RED_AGE_START + action] = (time_s - ended_s) / self.red_scale_seconds
        if not np.isfinite(state).all():
            raise ValueError("Observation contains nonfinite features")
        np.clip(state, 0, 1, out=state)
        return state
