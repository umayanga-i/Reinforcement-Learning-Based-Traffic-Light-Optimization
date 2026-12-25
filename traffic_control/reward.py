"""Incremental stopped-time accounting and interval rewards in simulation time."""
from dataclasses import dataclass

from .config import Reward
from .emergency_priority import VehicleSnapshot

REWARD_VERSION = 1
STOPPED_SPEED_MPS = 0.1


@dataclass(frozen=True)
class TickReward:
    normal_wait_vehicle_seconds: float
    emergency_wait_vehicle_seconds: float
    queued_vehicle_seconds: float
    normal_penalty: float
    emergency_penalty: float
    queue_penalty: float

    @property
    def utility(self) -> float:
        return -(self.normal_penalty + self.emergency_penalty + self.queue_penalty)


class WaitingLedger:
    """Keep accrued time when vehicles leave; charge only a tick's observed increments."""

    def __init__(self, settings: Reward):
        self.settings = settings
        self.stopped_seconds: dict[str, float] = {}

    def measure(self, traffic: VehicleSnapshot) -> TickReward:
        """Charge the one-second interval beginning at this snapshot."""
        normal = emergency = 0
        for vehicle_id, vehicle in traffic.inbound.items():
            if vehicle.speed_mps < STOPPED_SPEED_MPS:
                self.stopped_seconds[vehicle_id] = self.stopped_seconds.get(vehicle_id, 0) + 1
                normal += int(not vehicle.emergency)
                emergency += int(vehicle.emergency)
        queue = normal + emergency
        settings = self.settings
        return TickReward(
            normal, emergency, queue,
            settings.normal_wait * normal / settings.wait_scale_vehicle_seconds,
            settings.emergency_wait * emergency / settings.wait_scale_vehicle_seconds,
            settings.queue * queue / settings.queue_scale_vehicle_seconds,
        )


@dataclass
class IntervalReward:
    elapsed_s: int = 0
    discounted_return: float = 0.0
    normal_wait_vehicle_seconds: float = 0.0
    emergency_wait_vehicle_seconds: float = 0.0
    queued_vehicle_seconds: float = 0.0

    @property
    def average_queue_vehicles(self) -> float | None:
        return self.queued_vehicle_seconds / self.elapsed_s if self.elapsed_s else None

    def add(self, tick: TickReward, discount_per_second: float) -> None:
        self.discounted_return += discount_per_second ** self.elapsed_s * tick.utility
        self.normal_wait_vehicle_seconds += tick.normal_wait_vehicle_seconds
        self.emergency_wait_vehicle_seconds += tick.emergency_wait_vehicle_seconds
        self.queued_vehicle_seconds += tick.queued_vehicle_seconds
        self.elapsed_s += 1
