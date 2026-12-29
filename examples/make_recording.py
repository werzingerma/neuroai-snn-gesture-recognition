"""Generate a synthetic moving bar. No camera data or gesture labels are used."""

from pathlib import Path

import numpy as np


def moving_bar():
    events = []
    for step in range(25):
        # The leading edge turns pixels on, the trailing edge turns them off.
        left = 8 + 4 * step
        for y in range(24, 104):
            for polarity in (0, 1):
                events.append((left + 12 * polarity, y, step * 60_000, polarity))
    return np.array(events, dtype=[("x", "u2"), ("y", "u2"), ("t", "i8"), ("p", "u1")])


if __name__ == "__main__":
    np.savez_compressed(
        Path(__file__).with_name("moving_bar.npz"),
        events=moving_bar(),
        height=128,
        width=128,
    )
