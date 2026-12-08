"""Sanity checks. Run with:  python -m tests.test_basic   (from the repo root)"""
import io
import os
import pickle

import numpy as np

from amc.data import _SafeUnpickler
from amc.features import cumulants, extract_engineered, raw_polar


def _cum(x):
    x = x / np.sqrt(np.mean(np.abs(x) ** 2))
    return {k: v[0] for k, v in cumulants(x[None, :]).items()}


def test_cumulants_match_textbook():
    rng = np.random.default_rng(0)
    n = 200_000
    # Swami & Sadler (2000), unit-power constellations: (C40, C42, C63, C80)
    table = {
        "BPSK": (rng.choice([-1, 1], n) + 0j, -2, -2, 16, -272),
        "QPSK": (rng.choice([1, -1, 1j, -1j], n), 1, -1, 4, -34),
        "8PSK": (np.exp(1j * np.pi / 4 * rng.integers(0, 8, n)), 0, -1, 4, 1),
        "16QAM": (rng.choice([-3, -1, 1, 3], n) + 1j * rng.choice([-3, -1, 1, 3], n),
                  -0.68, -0.68, 2.08, -13.98),
    }
    for name, (x, c40, c42, c63, c80) in table.items():
        c = _cum(x)
        assert abs(c["C40"].real - c40) < 0.05, (name, c["C40"])
        assert abs(c["C42"] - c42) < 0.05, (name, c["C42"])
        assert abs(c["C63"].real - c63) < 0.3, (name, c["C63"])
        assert abs(c["C80"].real - c80) < 2.0, (name, c["C80"])


def test_features_finite_and_shaped():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(50, 2, 128)).astype(np.float32)
    df = extract_engineered(X)
    assert df.shape[0] == 50 and np.isfinite(df.to_numpy()).all()
    assert raw_polar(X).shape == (50, 255)


def test_unpickler_rejects_code():
    class Evil:
        def __reduce__(self):
            return (os.system, ("echo pwned",))
    buf = io.BytesIO(pickle.dumps({("BPSK", 0): Evil()}, protocol=2))
    try:
        _SafeUnpickler(buf, encoding="latin1").load()
    except pickle.UnpicklingError:
        return
    raise AssertionError("malicious pickle was not rejected")


def test_unpickler_accepts_arrays():
    d = {("BPSK", 0): np.zeros((3, 2, 128), np.float32)}
    out = _SafeUnpickler(io.BytesIO(pickle.dumps(d, protocol=2)), encoding="latin1").load()
    assert out[("BPSK", 0)].shape == (3, 2, 128)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
