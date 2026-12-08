"""Write a small synthetic dataset in the RadioML2016.10a pickle layout, for testing only.

    python tests/make_synthetic.py data/synthetic_dict.pkl --per-key 100

The signals are crude (8 samples/symbol, random phase and small frequency offset, AWGN)
but have the same keys, shapes and dtypes as the real file, so the whole pipeline can
be exercised without the real data. Results on it mean nothing.
"""
import argparse
import pickle

import numpy as np

MODS = ["8PSK", "AM-DSB", "AM-SSB", "BPSK", "CPFSK", "GFSK", "PAM4", "QAM16", "QAM64",
        "QPSK", "WBFM"]
SNRS = list(range(-20, 20, 2))
N, SPS = 128, 8


def lowpass_noise(rng, n, k=16):
    w = rng.normal(size=(n, N + k))
    return np.array([np.convolve(r, np.ones(k) / k, "valid")[:N] for r in w])


def symbols(rng, n, mod):
    ns = N // SPS + 1
    if mod == "BPSK":
        s = rng.choice([-1, 1], (n, ns)) + 0j
    elif mod == "QPSK":
        s = np.exp(1j * (np.pi / 4 + np.pi / 2 * rng.integers(0, 4, (n, ns))))
    elif mod == "8PSK":
        s = np.exp(1j * np.pi / 4 * rng.integers(0, 8, (n, ns)))
    elif mod == "PAM4":
        s = rng.choice([-3, -1, 1, 3], (n, ns)) + 0j
    else:
        m = 4 if mod == "QAM16" else 8
        lv = np.arange(-m + 1, m, 2)
        s = rng.choice(lv, (n, ns)) + 1j * rng.choice(lv, (n, ns))
    x = np.repeat(s, SPS, axis=1)[:, :N]
    return x


def gen(rng, mod, n):
    t = np.arange(N)
    if mod in ("BPSK", "QPSK", "8PSK", "PAM4", "QAM16", "QAM64"):
        x = symbols(rng, n, mod)
    elif mod in ("CPFSK", "GFSK"):
        bits = rng.choice([-1, 1], (n, N // SPS + 1))
        f = np.repeat(bits, SPS, axis=1)[:, :N].astype(float)
        if mod == "GFSK":
            g = np.exp(-0.5 * (np.arange(-8, 9) / 3) ** 2)
            f = np.array([np.convolve(r, g / g.sum(), "same") for r in f])
        x = np.exp(1j * np.cumsum(np.pi * 0.5 * f / SPS, axis=1))
    elif mod == "AM-DSB":
        m = lowpass_noise(rng, n)
        x = (1 + 0.5 * m / np.abs(m).max(axis=1, keepdims=True)) + 0j
    elif mod == "AM-SSB":
        m = lowpass_noise(rng, n)
        M = np.fft.fft(m, axis=1)
        M[:, N // 2:] = 0
        x = np.fft.ifft(2 * M, axis=1)
    else:  # WBFM
        m = lowpass_noise(rng, n)
        x = np.exp(1j * 3 * np.cumsum(m, axis=1) / 4)
    phase = rng.uniform(0, 2 * np.pi, (n, 1))
    fo = rng.normal(0, 0.002, (n, 1))
    x = x * np.exp(1j * (phase + 2 * np.pi * fo * t))
    return x / np.sqrt(np.mean(np.abs(x) ** 2, axis=1, keepdims=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--per-key", type=int, default=100)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    d = {}
    for m in MODS:
        for s in SNRS:
            x = gen(rng, m, a.per_key)
            nv = 10 ** (-s / 10)
            x = x + np.sqrt(nv / 2) * (rng.normal(size=x.shape) + 1j * rng.normal(size=x.shape))
            x = 0.01 * x  # the real data is scaled small, like this
            d[(m, s)] = np.stack([x.real, x.imag], axis=1).astype(np.float32)
    with open(a.out, "wb") as f:
        pickle.dump(d, f, protocol=2)
    print(f"wrote {len(d)} keys x {a.per_key} records to {a.out}")


if __name__ == "__main__":
    main()
