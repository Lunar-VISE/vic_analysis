import heapq
import math
from collections.abc import Iterable
from numbers import Real

import numpy as np


class ExactMedianTracker:
    def __init__(self, initial_values: object = ()) -> None:
        # Initializing lower and upper lists
        self._lower: list[int | float] = []
        self._upper: list[int | float] = []

        # Adds initial values
        self.add(initial_values)

    def _values(self, values: object) -> Iterable[float]:
        """
        Ensures that input values are an iterable, no matter the type.

        Raises
        ------
        TypeError
            If values is not able to be converted to an iterable.
        """
        if isinstance(values, np.ndarray):
            for value in values.ravel():
                yield from self._values(value)
        elif isinstance(values, Real) and not isinstance(values, (bool, np.bool)):
            if isinstance(values, float) and not math.isfinite(values):
                raise ValueError("Values must be finite.")
            yield values
        elif isinstance(values, Iterable) and not isinstance(values, (str, bytes)):
            for value in values:
                yield from self._values(value)
        else:
            raise TypeError(f"Unsupported value type: {type(values).__name__}")

    def add(self, values: object) -> None:
        for value in self._values(values):
            # Pushes to lower first, negated because of min heap
            heapq.heappush(self._lower, -value)

            # Takest the largest lower value and gives it to upper, negated.
            largest_lower = -heapq.heappop(self._lower)
            heapq.heappush(self._upper, largest_lower)

            # If the lower is now shorter than upper, give the smallest upper to lower.
            if len(self._lower) < len(self._upper):
                smallest_upper = heapq.heappop(self._upper)
                heapq.heappush(self._lower, -smallest_upper)

    @property
    def median(self) -> float:
        """Current median of the tracker."""
        if not self._lower:
            raise ValueError("Cannot compute median of an empty stream.")

        # In the case that the median is exactly one of the list values.
        if len(self._lower) > len(self._upper):
            return -self._lower[0]

        # In the case where the median lies betwixt two values.
        return (-self._lower[0] + self._upper[0]) / 2.0

    def __len__(self) -> int:
        return len(self._lower) + len(self._upper)


class ApproximateMedianTracker:
    def __init__(self, median: float, *, step: float = 0.1, decay: float = 0.0) -> None:
        if step <= 0:
            raise ValueError("step must be positive")
        if not 0 <= decay <= 1:
            raise ValueError("decay must be between 0 and 1")

        self.median = float(median)
        self.step = step
        self.decay = decay
        self.n = 0

    def add(self, values: object) -> None:
        # === Type Narrowing ===
        if isinstance(values, np.ndarray):
            for value in values.ravel():
                self.add(value)
            return

        if isinstance(values, Iterable) and not isinstance(values, (str, bytes)):
            for value in values:
                self.add(value)
            return

        if not isinstance(values, Real):
            raise TypeError(f"Unsupported type: {type(values).__name__}")

        value = float(values)
        if not np.isfinite(value):
            return

        self.n += 1
        rate = self.step / (1 + (self.decay * (self.n - 1)))

        if value > self.median:
            self.median += 0.5 * rate
        elif value < self.median:
            self.median -= 0.5 * rate
