"""Uniform FIFO replay and target calculations for variable-duration DQN decisions."""
from dataclasses import dataclass
import math
from numbers import Integral
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike

from .observation import STATE_DIM, StateVector
from .signal_plan import ACTION_COUNT


@dataclass(frozen=True)
class Transition:
    state: StateVector
    requested_action: int
    discounted_return: float
    next_state: StateVector | None
    elapsed_s: int

    @property
    def terminal(self) -> bool:
        return self.next_state is None


def checked_state(values: ArrayLike) -> StateVector:
    state = np.asarray(values, dtype=np.float32)
    if state.shape != (STATE_DIM,) or not np.isfinite(state).all() or np.any((state < 0) | (state > 1)):
        raise ValueError(f"Expected {STATE_DIM} finite normalized state features")
    return state


class ReplayBuffer:
    def __init__(self, capacity: int, rng: np.random.Generator):
        if capacity < 1:
            raise ValueError("Replay capacity must be positive")
        self.capacity = capacity
        self.rng = rng
        self._next_index = 0
        self._transitions: list[Transition] = []

    def __len__(self) -> int:
        return len(self._transitions)

    def append(self, transition: Transition) -> None:
        action = transition.requested_action
        elapsed_s = transition.elapsed_s
        if (isinstance(action, bool) or not isinstance(action, Integral) or not 0 <= action < ACTION_COUNT
                or isinstance(elapsed_s, bool) or not isinstance(elapsed_s, Integral) or elapsed_s < 1
                or not math.isfinite(transition.discounted_return)):
            raise ValueError("Invalid replay action, duration or return")
        state = checked_state(transition.state).copy()
        next_state = None if transition.terminal else checked_state(transition.next_state).copy()
        state.setflags(write=False)
        if next_state is not None:
            next_state.setflags(write=False)
        stored = Transition(state, int(action), transition.discounted_return, next_state, int(elapsed_s))
        if len(self) < self.capacity:
            self._transitions.append(stored)
        else:
            self._transitions[self._next_index] = stored
        self._next_index = (self._next_index + 1) % self.capacity

    def save(self, path: Path) -> None:
        rows = self._transitions
        states = np.asarray([r.state for r in rows], dtype=np.float32).reshape(-1, STATE_DIM)
        following = np.zeros_like(states)
        for i, row in enumerate(rows):
            if not row.terminal:
                following[i] = row.next_state
        np.savez_compressed(path, states=states, following=following, index=self._next_index,
                            actions=[r.requested_action for r in rows], returns=[r.discounted_return for r in rows],
                            elapsed=[r.elapsed_s for r in rows], terminal=[r.terminal for r in rows])

    def restore(self, path: Path) -> None:
        with np.load(path, allow_pickle=False) as data:
            restored = ReplayBuffer(self.capacity, self.rng)
            for state, action, reward, following, elapsed, terminal in zip(
                *(data[k] for k in ("states", "actions", "returns", "following", "elapsed", "terminal")),
                strict=True,
            ):
                restored.append(Transition(state, action, reward, None if terminal else following, elapsed))
            index = int(data["index"])
            if not 0 <= index < self.capacity or (len(restored) < self.capacity and index != len(restored)):
                raise ValueError("Invalid saved replay cursor")
            self._transitions, self._next_index = restored._transitions, index

    def sample(self, size: int) -> tuple[Transition, ...]:
        if not 1 <= size <= len(self):
            raise ValueError("Replay sample size must be positive and no greater than the buffer size")
        return tuple(self._transitions[index] for index in self.rng.choice(len(self), size, replace=False))


def q_targets(
    q_current: StateVector, transitions: tuple[Transition, ...],
    bootstrap_q: StateVector, discount_per_second: float,
) -> StateVector:
    """Update only requested actions. Bootstrap values are ordered by nonterminal sample."""
    nonterminal = np.array([not row.terminal for row in transitions], dtype=bool)
    if q_current.shape != (len(transitions), ACTION_COUNT) or bootstrap_q.shape != (nonterminal.sum(),):
        raise ValueError("Q-value arrays do not match the replay batch")
    elapsed_s = np.array([row.elapsed_s for row in transitions])
    returns = np.array([row.discounted_return for row in transitions], dtype=np.float64)
    returns[nonterminal] += np.power(discount_per_second, elapsed_s[nonterminal]) * bootstrap_q
    targets = q_current.copy()
    targets[np.arange(len(transitions)), [row.requested_action for row in transitions]] = returns
    return targets
