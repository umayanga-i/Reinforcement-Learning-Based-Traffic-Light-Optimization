"""Derive reproducible independent streams per split, scenario and repetition."""
import random
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RunSeeds:
    python: int
    numpy: int
    tensorflow: int
    sumo: int

    @classmethod
    def derive(cls, root: int, scenario: int, repetition: int) -> "RunSeeds":
        sequence = np.random.SeedSequence([root, scenario, repetition])
        return cls(*(int(word) % 2**31 for word in sequence.generate_state(4)))

    def apply(self, *, tensorflow: bool = False) -> np.random.Generator:
        if tensorflow:
            import tensorflow as tf
            tf.keras.utils.set_random_seed(self.tensorflow)
            tf.config.experimental.enable_op_determinism()
        random.seed(self.python)
        np.random.seed(self.numpy)
        return np.random.default_rng(self.numpy)
