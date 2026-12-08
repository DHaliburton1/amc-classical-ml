"""Loading RadioML2016.10a safely, caching it as .npz, and the fixed train/test split.

The dataset ships as a Python 2 pickle (RML2016.10a_dict.pkl from DeepSig, or
RML2016.10a_dict.dat from Kaggle mirrors). It is a dict keyed by (modulation, snr)
with float32 arrays of shape (1000, 2, 128): row 0 is I, row 1 is Q.

Unpickling can execute arbitrary code, so the loader uses a restricted Unpickler that
only resolves the handful of numpy names needed to rebuild arrays. Anything else in
the file raises an error before it can run. After the first load the data is written
to an .npz cache, and every later stage reads the cache instead of the pickle.
"""
from __future__ import annotations

import importlib
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

from .utils import LOG, cache_dir, resolve

# (module, name) pairs a numpy-array pickle legitimately needs.
_ALLOWED = {
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "scalar"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("copy_reg", "_reconstructor"),
    ("copyreg", "_reconstructor"),
    ("__builtin__", "object"),
    ("builtins", "object"),
    ("_codecs", "encode"),   # how Python 3 writes bytes into protocol-2 pickles; harmless
}
_MODULE_ALIASES = {
    "numpy.core.multiarray": "numpy._core.multiarray",  # numpy 2 moved numpy.core
    "copy_reg": "copyreg",                              # python 2 name
    "__builtin__": "builtins",
}


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in _ALLOWED:
            raise pickle.UnpicklingError(
                f"Refusing to load '{module}.{name}' from the dataset file. A genuine "
                "RadioML pickle only contains numpy arrays; this file may be corrupted "
                "or tampered with.")
        mod_name = _MODULE_ALIASES.get(module, module)
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            mod = importlib.import_module(module)
        return getattr(mod, name)


def _safe_load_pickle(path: Path) -> dict:
    with open(path, "rb") as f:
        return _SafeUnpickler(f, encoding="latin1").load()


@dataclass
class Dataset:
    X: np.ndarray        # (n, 2, 128) float32, I and Q
    y: np.ndarray        # (n,) int  modulation index into `mods`
    snr: np.ndarray      # (n,) int  SNR in dB
    mods: list           # sorted modulation names
    snrs: list           # sorted SNR values

    @property
    def strat(self) -> np.ndarray:
        """Joint (modulation, SNR) label used for every stratified split."""
        snr_idx = np.searchsorted(np.array(self.snrs), self.snr)
        return self.y * 100 + snr_idx

    @property
    def iq(self) -> np.ndarray:
        """Complex baseband samples, shape (n, 128)."""
        return self.X[:, 0, :].astype(np.float64) + 1j * self.X[:, 1, :].astype(np.float64)

    def subset(self, idx: np.ndarray) -> "Dataset":
        return Dataset(self.X[idx], self.y[idx], self.snr[idx], self.mods, self.snrs)


def _validate(raw: dict, expect_per_key: int | None) -> None:
    if not isinstance(raw, dict) or not raw:
        raise ValueError("Dataset file did not contain a non-empty dict.")
    for k, v in raw.items():
        if not (isinstance(k, tuple) and len(k) == 2):
            raise ValueError(f"Unexpected key {k!r}; expected (modulation, snr).")
        if not isinstance(v, np.ndarray) or v.ndim != 3 or v.shape[1:] != (2, 128):
            raise ValueError(f"Key {k}: expected array (*, 2, 128), got {getattr(v, 'shape', type(v))}.")
        if expect_per_key and v.shape[0] != expect_per_key:
            raise ValueError(f"Key {k}: expected {expect_per_key} records, got {v.shape[0]}.")
        if not np.all(np.isfinite(v)):
            raise ValueError(f"Key {k}: contains NaN or inf.")


def load_dataset(cfg: dict) -> Dataset:
    cache = cache_dir(cfg) / "rml2016a.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        ds = Dataset(z["X"], z["y"], z["snr"], list(z["mods"]), [int(s) for s in z["snrs"]])
    else:
        src = resolve(cfg, "raw_data")
        if not src.exists():
            raise FileNotFoundError(
                f"Dataset not found at {src}. Put RML2016.10a_dict.dat (or .pkl) there, "
                "or change paths.raw_data in the config.")
        LOG.info("Loading %s with the restricted unpickler ...", src)
        raw = _safe_load_pickle(src)
        _validate(raw, cfg["data"].get("expect_per_key"))
        mods = sorted({k[0] if isinstance(k[0], str) else k[0].decode() for k in raw})
        snrs = sorted({int(k[1]) for k in raw})
        Xs, ys, ss = [], [], []
        for (m, s), arr in sorted(raw.items(), key=lambda kv: (str(kv[0][0]), int(kv[0][1]))):
            m = m if isinstance(m, str) else m.decode()
            Xs.append(arr.astype(np.float32))
            ys.append(np.full(len(arr), mods.index(m), dtype=np.int16))
            ss.append(np.full(len(arr), int(s), dtype=np.int16))
        ds = Dataset(np.concatenate(Xs), np.concatenate(ys), np.concatenate(ss), mods, snrs)
        np.savez(cache, X=ds.X, y=ds.y, snr=ds.snr, mods=np.array(mods), snrs=np.array(snrs))
        LOG.info("Cached dataset to %s", cache)

    LOG.info("Dataset: %d records, %d classes %s, SNR %d..%d dB",
             len(ds.y), len(ds.mods), ds.mods, ds.snrs[0], ds.snrs[-1])

    frac = cfg["data"].get("subsample_fraction", 1.0)
    if frac < 1.0:  # quick/debug runs: stratified subsample, same seed every time
        sss = StratifiedShuffleSplit(n_splits=1, train_size=frac, random_state=cfg["seed"])
        idx, _ = next(sss.split(np.zeros(len(ds.y)), ds.strat))
        ds = ds.subset(np.sort(idx))
        LOG.info("Subsampled to %d records (fraction %.3f)", len(ds.y), frac)
    return ds


def get_split(cfg: dict, ds: Dataset) -> tuple[np.ndarray, np.ndarray]:
    """Fixed stratified train/test split, saved to disk so every stage uses the same one."""
    path = cache_dir(cfg) / f"split_{cfg['name']}_n{len(ds.y)}_seed{cfg['seed']}.npz"
    if path.exists():
        z = np.load(path)
        return z["train"], z["test"]
    sss = StratifiedShuffleSplit(n_splits=1, test_size=cfg["split"]["test_size"],
                                 random_state=cfg["seed"])
    tr, te = next(sss.split(np.zeros(len(ds.y)), ds.strat))
    tr, te = np.sort(tr), np.sort(te)
    np.savez(path, train=tr, test=te)
    LOG.info("Created split: %d train / %d test -> %s", len(tr), len(te), path.name)
    return tr, te


def stratified_subsample(idx: np.ndarray, strat: np.ndarray, n: int | None, seed: int) -> np.ndarray:
    """Subsample `idx` to n records keeping (mod, SNR) proportions. None/too-large -> all."""
    if n is None or n >= len(idx):
        return idx
    sss = StratifiedShuffleSplit(n_splits=1, train_size=int(n), random_state=seed)
    keep, _ = next(sss.split(np.zeros(len(idx)), strat[idx]))
    return np.sort(idx[keep])


def cv_splits(strat_sub: np.ndarray, folds: int, seed: int) -> list:
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(strat_sub)), strat_sub))
