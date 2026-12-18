"""One clock for every process, so a benchmark can compare timestamps across them."""
import time


def now() -> float:
    """Seconds since the epoch, with sub-millisecond resolution on Windows."""
    return time.time_ns() / 1e9
