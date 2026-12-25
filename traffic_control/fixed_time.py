"""Predefined cyclic requests, clocked only by delivered ordinary green."""
from .config import FixedTime
from .signal_safety import AppliedSignal


class FixedSchedule:
    def __init__(self, plan: FixedTime):
        self.plan = plan
        self.slot = 0
        self.served_s = 0

    @property
    def request(self) -> int:
        return self.plan.sequence[self.slot]

    def observe(self, signal: AppliedSignal) -> None:
        mandatory = signal.priority_action is not None or signal.reason == "normal_service"
        if mandatory and self.served_s:
            self._advance()
        elif not mandatory and signal.green_action == self.request:
            self.served_s += 1
            if self.served_s == self.plan.green_seconds[self.slot]:
                self._advance()

    def _advance(self) -> None:
        self.slot = (self.slot + 1) % len(self.plan.sequence)
        self.served_s = 0
