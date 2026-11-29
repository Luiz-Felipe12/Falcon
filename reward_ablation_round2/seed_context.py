"""Deterministic seed namespaces for one experiment repetition."""

from contextlib import contextmanager

import numpy as np


class SeedContext:
    def __init__(self, repetition):
        self.repetition = int(repetition)

    def seed(self, namespace, index=0):
        sequence = np.random.SeedSequence(
            [self.repetition, sum(namespace.encode("utf-8")), int(index)]
        )
        return int(sequence.generate_state(1, dtype=np.uint32)[0])

    def sample(self):
        # Preserve the historical LR sample and split exactly.
        return self.repetition

    def split(self):
        return self.repetition

    def static_policy(self, index):
        # Preserve the historical LR policy streams.
        return self.repetition * 1000 + int(index)

    def xgb(self, namespace, index=0):
        return self.seed(namespace, index)

    @contextmanager
    def global_numpy(self, seed):
        state = np.random.get_state()
        np.random.seed(seed)
        try:
            yield
        finally:
            np.random.set_state(state)
