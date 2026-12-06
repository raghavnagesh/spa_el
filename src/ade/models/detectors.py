"""Thin wrapper around River's concept-drift detectors (API-version tolerant)."""
from __future__ import annotations


def make_detector(name: str = "adwin", delta: float = 0.002):
    from river import drift

    name = name.lower()
    if name == "adwin":
        return drift.ADWIN(delta=delta)
    if name == "page_hinkley":
        return drift.PageHinkley(min_instances=60, delta=0.005, threshold=20.0)
    binary = drift.binary
    if name == "ddm":
        return binary.DDM()
    if name == "eddm":
        return binary.EDDM()
    if name == "hddm_w":
        return binary.HDDM_W()
    raise ValueError(f"Unknown detector '{name}'")


def update_detector(det, value: float) -> bool:
    """Feed one value (0/1 error) and return True if a drift was signalled."""
    out = det.update(value)
    if isinstance(out, tuple):          # river < 0.19 returned (in_drift, in_warning)
        return bool(out[0])
    return bool(getattr(det, "drift_detected", False))
