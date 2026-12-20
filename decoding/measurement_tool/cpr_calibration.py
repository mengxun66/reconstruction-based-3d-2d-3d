"""Bounded additive calibration for automatically measured plaza coverage."""


def adjust_cpr(raw: float, coverage: float, offset: float) -> float:
    """Preserve an undetected plaza and cap the estimate at unbuilt site area."""
    if raw <= 0:
        return 0.0
    return max(0.0, min(1.0 - coverage, raw + offset))
