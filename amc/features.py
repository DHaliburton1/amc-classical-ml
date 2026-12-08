"""Feature extraction from complex baseband IQ records (n, 128).

Every feature is computed from one record on its own (no statistics shared across
records), so computing them for the whole dataset up front cannot leak test
information. Anything fitted across records (scaling, PCA) lives inside the
scikit-learn Pipeline and is fitted on training folds only.

Groups
  raw_iq    256  I then Q samples, unprocessed                         (F0_raw)
  raw_polar 255  normalized amplitude (128) + wrapped phase steps (127)  (F0_polar)
  amp            envelope statistics (Azzouz & Nandi style key features)
  phase          instantaneous phase / frequency statistics, PSK phase-order coherence
  cum            normalized higher-order cumulants (Swami & Sadler)
  spec           spectral shape and spectral lines of x, x^2, x^4, |x|^2
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .utils import LOG

EPS = 1e-12


# --------------------------------------------------------------------------- helpers
def power_normalize(x: np.ndarray) -> np.ndarray:
    p = np.mean(np.abs(x) ** 2, axis=1, keepdims=True)
    return x / np.sqrt(p + EPS)


def _masked_std(v: np.ndarray, mask: np.ndarray, min_count: int = 8) -> np.ndarray:
    """Row-wise std over masked entries; rows with < min_count entries use all entries."""
    cnt = mask.sum(axis=1)
    use = np.where((cnt >= min_count)[:, None], mask, True)
    n = use.sum(axis=1)
    mean = np.where(use, v, 0).sum(axis=1) / n
    var = np.where(use, (v - mean[:, None]) ** 2, 0).sum(axis=1) / n
    return np.sqrt(var)


def _kurt(v: np.ndarray) -> np.ndarray:
    c = v - v.mean(axis=1, keepdims=True)
    m2 = np.mean(c ** 2, axis=1)
    return np.mean(c ** 4, axis=1) / (m2 ** 2 + EPS)


def _skew(v: np.ndarray) -> np.ndarray:
    c = v - v.mean(axis=1, keepdims=True)
    m2 = np.mean(c ** 2, axis=1)
    return np.mean(c ** 3, axis=1) / (m2 ** 1.5 + EPS)


def symlog(v: np.ndarray) -> np.ndarray:
    """sign(v)*log10(1+|v|): tames the huge range of 6th/8th-order cumulants."""
    return np.sign(v) * np.log10(1.0 + np.abs(v))


# --------------------------------------------------------------------------- groups
def amp_features(xn: np.ndarray) -> dict:
    a = np.abs(xn)
    ma = a.mean(axis=1, keepdims=True)
    an = a / (ma + EPS)            # normalized amplitude, mean 1
    acn = an - 1.0                 # normalized-centered amplitude
    N = xn.shape[1]
    spec = np.abs(np.fft.fft(acn, axis=1)) ** 2 / N
    return {
        "amp_gamma_max": spec.max(axis=1),               # envelope spectral peak
        "amp_sigma_aa": np.std(np.abs(acn), axis=1),     # std of |centered amplitude|
        "amp_sigma_a": np.std(acn, axis=1),              # envelope variation
        "amp_kurt": _kurt(acn),
        "amp_skew": _skew(acn),
        "amp_papr": (a ** 2).max(axis=1) / (np.mean(a ** 2, axis=1) + EPS),
        "amp_mean": ma[:, 0],                            # =1 constant envelope, <1 otherwise
        "amp_min": an.min(axis=1),                       # dips toward zero (AM, PAM4, QAM)
        "amp_frac_low": np.mean(an < 0.5, axis=1),
        "amp_power_var": np.var(a ** 2, axis=1),
    }


def phase_features(xn: np.ndarray, amp_threshold: float = 1.0) -> dict:
    N = xn.shape[1]
    t = np.arange(N, dtype=np.float64)
    tc = t - t.mean()
    a = np.abs(xn)
    an = a / (a.mean(axis=1, keepdims=True) + EPS)
    mask = an > amp_threshold            # classic weak-sample rejection threshold a_t

    ph = np.unwrap(np.angle(xn), axis=1)
    # remove the linear trend (carrier frequency/phase offset) by least squares
    slope = (ph * tc).sum(axis=1) / (tc ** 2).sum()
    ph_nl = ph - ph.mean(axis=1, keepdims=True) - slope[:, None] * tc
    phc = np.angle(np.exp(1j * ph_nl))   # wrapped to [-pi, pi]

    dphi = np.angle(xn[:, 1:] * np.conj(xn[:, :-1]))   # phase step per sample
    f = dphi / (2 * np.pi)                             # instantaneous frequency
    fn = f - f.mean(axis=1, keepdims=True)
    mask_f = mask[:, 1:] & mask[:, :-1]

    feats = {
        "ph_sigma_ap": _masked_std(np.abs(phc), mask),   # std of |nonlinear phase|
        "ph_sigma_dp": _masked_std(phc, mask),           # std of nonlinear phase
        "ph_sigma_af": _masked_std(np.abs(fn), mask_f),  # std of |centered inst. freq|
        "ph_sigma_f": np.std(fn, axis=1),
        "ph_f_kurt": _kurt(fn),
        "ph_f_absmean": np.mean(np.abs(fn), axis=1),
        "ph_dphi_absmean": np.mean(np.abs(dphi), axis=1),
        "ph_dphi_std": np.std(dphi, axis=1),
        "ph_zcr": 0.5 * (np.mean(np.diff(np.sign(xn.real), axis=1) != 0, axis=1)
                         + np.mean(np.diff(np.sign(xn.imag), axis=1) != 0, axis=1)),
    }
    # phase-order coherence |E[exp(j*M*phase)]|: near 1 for M-PSK when M matches
    for M in (2, 4, 8):
        feats[f"ph_R{M}"] = np.abs(np.mean(np.exp(1j * M * ph_nl), axis=1))
    return feats


def cumulants(x: np.ndarray) -> dict:
    """Complex cumulants of zero-mean x. M_pq = E[x^(p-q) conj(x)^q]."""
    x = x - x.mean(axis=1, keepdims=True)
    xc = np.conj(x)
    x2, a2 = x * x, (x * xc).real
    M20 = np.mean(x2, axis=1)
    M21 = np.mean(a2, axis=1)
    M22 = np.conj(M20)
    M40 = np.mean(x2 * x2, axis=1)
    M41 = np.mean(x2 * x * xc, axis=1)
    M42 = np.mean(a2 * a2, axis=1)
    M43 = np.conj(M41)
    M60 = np.mean(x2 * x2 * x2, axis=1)
    M61 = np.mean(x2 * x2 * a2, axis=1)
    M62 = np.mean(x2 * a2 * a2, axis=1)
    M63 = np.mean(a2 * a2 * a2, axis=1)
    M80 = np.mean((x2 * x2) ** 2, axis=1)

    C = {
        "C20": M20,
        "C21": M21,
        "C40": M40 - 3 * M20 ** 2,
        "C41": M41 - 3 * M20 * M21,
        "C42": M42 - np.abs(M20) ** 2 - 2 * M21 ** 2,
        "C60": M60 - 15 * M20 * M40 + 30 * M20 ** 3,
        "C61": M61 - 5 * M21 * M40 - 10 * M20 * M41 + 30 * M20 ** 2 * M21,
        "C62": (M62 - 6 * M20 * M42 - 8 * M21 * M41 - M22 * M40
                + 6 * M20 ** 2 * M22 + 24 * M21 ** 2 * M20),
        "C63": (M63 - 9 * M21 * M42 + 12 * M21 ** 3 - 3 * M20 * M43
                - 3 * M22 * M41 + 18 * M20 * M21 * M22),
        "C80": M80 - 35 * M40 ** 2 - 28 * M60 * M20 + 420 * M40 * M20 ** 2 - 630 * M20 ** 4,
    }
    return C


def cum_features(xn: np.ndarray) -> dict:
    C = cumulants(xn)
    c21 = C["C21"].real + EPS
    order = {"C20": 2, "C40": 4, "C41": 4, "C42": 4, "C60": 6, "C61": 6,
             "C62": 6, "C63": 6, "C80": 8}
    feats = {}
    for k, p in order.items():
        v = C[k] / c21 ** (p / 2)          # scale-invariant
        if k in ("C42", "C63"):            # real-valued and phase invariant: keep sign
            val = v.real
        else:                              # complex: magnitude is invariant to phase offset
            val = np.abs(v)
        feats[f"cum_{k}"] = symlog(val) if p >= 6 else val
    return feats


def spec_features(xn: np.ndarray, nfft: int = 256) -> dict:
    N = xn.shape[1]
    w = np.hanning(N)
    freqs = np.fft.fftshift(np.fft.fftfreq(nfft))
    feats = {}

    def psd(sig):
        return np.fft.fftshift(np.abs(np.fft.fft(sig * w, n=nfft, axis=1)) ** 2, axes=1)

    S1 = psd(xn)
    P = S1 / (S1.sum(axis=1, keepdims=True) + EPS)
    centroid = (P * freqs).sum(axis=1)
    spread = np.sqrt((P * (freqs - centroid[:, None]) ** 2).sum(axis=1))
    pos = (P * (freqs > 0)).sum(axis=1)
    neg = (P * (freqs < 0)).sum(axis=1)
    sorted_p = -np.sort(-P, axis=1)
    bw90 = (np.cumsum(sorted_p, axis=1) < 0.9).sum(axis=1) / nfft
    feats.update({
        "spec_peak_x1": P.max(axis=1),                                   # carrier line (AM-DSB)
        "spec_flatness": np.exp(np.mean(np.log(S1 + EPS), axis=1)) / (S1.mean(axis=1) + EPS),
        "spec_centroid_abs": np.abs(centroid),
        "spec_spread": spread,
        "spec_asym": (pos - neg) / (pos + neg + EPS),                   # one-sided spectrum (SSB)
        "spec_asym_abs": np.abs(pos - neg) / (pos + neg + EPS),
        "spec_bw90": bw90,
        "spec_kurt": _kurt(P),
    })
    # spectral lines of x^2 and x^4: squaring strips BPSK, 4th power strips QPSK
    for k in (2, 4):
        Sk = psd(xn ** k)
        feats[f"spec_peak_x{k}"] = Sk.max(axis=1) / (Sk.sum(axis=1) + EPS)
    # envelope spectrum (non-DC): symbol-rate line for non-constant-envelope signals
    env = np.abs(xn) ** 2
    env = env - env.mean(axis=1, keepdims=True)
    Se = psd(env)
    feats["spec_peak_env"] = Se.max(axis=1) / (Se.sum(axis=1) + EPS)
    return feats


# --------------------------------------------------------------------------- driver
ENGINEERED_GROUPS = ("amp", "phase", "cum", "spec")


def extract_engineered(X: np.ndarray, amp_threshold: float = 1.0,
                       chunk_size: int = 20000) -> pd.DataFrame:
    """X: (n, 2, 128) float. Returns DataFrame with columns prefixed by group."""
    parts = []
    n = len(X)
    for start in range(0, n, chunk_size):
        xb = X[start:start + chunk_size]
        x = xb[:, 0, :].astype(np.float64) + 1j * xb[:, 1, :].astype(np.float64)
        xn = power_normalize(x)
        feats = {}
        feats.update(amp_features(xn))
        feats.update(phase_features(xn, amp_threshold))
        feats.update(cum_features(xn))
        feats.update(spec_features(xn))
        parts.append(pd.DataFrame(feats))
        LOG.info("  features: %d / %d records", min(start + chunk_size, n), n)
    df = pd.concat(parts, ignore_index=True).astype(np.float32)
    bad = ~np.isfinite(df.to_numpy())
    if bad.any():
        LOG.warning("Replacing %d non-finite feature values with 0", int(bad.sum()))
        df = df.mask(~np.isfinite(df), 0.0)
    return df


def raw_iq(X: np.ndarray) -> np.ndarray:
    return X.reshape(len(X), -1).astype(np.float32)


def raw_polar(X: np.ndarray) -> np.ndarray:
    x = X[:, 0, :].astype(np.float64) + 1j * X[:, 1, :].astype(np.float64)
    xn = power_normalize(x)
    a = np.abs(xn)
    dphi = np.angle(xn[:, 1:] * np.conj(xn[:, :-1]))
    return np.hstack([a, dphi]).astype(np.float32)


GROUP_PREFIX = {"amp": "amp_", "phase": "ph_", "cum": "cum_", "spec": "spec_"}

# Feature-set registry. "pca": True means PCA is added to the model pipeline.
FEATURE_SETS = {
    "F0_raw":      {"groups": ["raw_iq"], "desc": "raw I/Q samples (256)"},
    "F0_raw_pca":  {"groups": ["raw_iq"], "pca": True, "desc": "raw I/Q + PCA (95% var)"},
    "F0_polar":    {"groups": ["raw_polar"], "desc": "amplitude + phase-step sequences (255)"},
    "F1":          {"groups": ["amp"], "desc": "amplitude"},
    "F2":          {"groups": ["amp", "phase"], "desc": "amplitude + phase"},
    "F3":          {"groups": ["amp", "phase", "cum"], "desc": "amplitude + phase + cumulants"},
    "F4":          {"groups": ["amp", "phase", "cum", "spec"], "desc": "all engineered"},
    "only_phase":  {"groups": ["phase"], "desc": "phase only"},
    "only_cum":    {"groups": ["cum"], "desc": "cumulants only"},
    "only_spec":   {"groups": ["spec"], "desc": "spectral only"},
    "F4_no_amp":   {"groups": ["phase", "cum", "spec"], "desc": "all minus amplitude"},
    "F4_no_phase": {"groups": ["amp", "cum", "spec"], "desc": "all minus phase"},
    "F4_no_cum":   {"groups": ["amp", "phase", "spec"], "desc": "all minus cumulants"},
    # (all minus spectral is exactly F3)
    "F4_plus_raw": {"groups": ["amp", "phase", "cum", "spec", "raw_iq"], "desc": "all + raw I/Q"},
}
