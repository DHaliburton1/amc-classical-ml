"""Shared helpers: config loading, logging, stage bookkeeping, timing, JSON I/O."""
from __future__ import annotations

import copy
import json
import logging
import os
import platform
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
LOG = logging.getLogger("amc")


# --------------------------------------------------------------------------- config
def _deep_update(base: dict, new: dict) -> dict:
    for k, v in (new or {}).items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path: str | Path) -> dict:
    """Load a YAML config. A config may name a parent with `inherit: other.yaml`."""
    path = Path(path)
    if not path.is_absolute():
        path = (ROOT / path) if not path.exists() else path.resolve()
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    parent = cfg.pop("inherit", None)
    if parent:
        base = load_config(path.parent / parent)
        cfg = _deep_update(copy.deepcopy(base), cfg)
    cfg["_config_path"] = str(path)
    return cfg


def resolve(cfg: dict, key: str) -> Path:
    """Paths in the config are relative to the repo root unless absolute."""
    p = Path(cfg["paths"][key])
    return p if p.is_absolute() else ROOT / p


def results_dir(cfg: dict, stage: str | None = None) -> Path:
    d = resolve(cfg, "results") / cfg["name"]
    if stage:
        d = d / stage
    d.mkdir(parents=True, exist_ok=True)
    return d


def cache_dir(cfg: dict) -> Path:
    d = resolve(cfg, "cache")
    d.mkdir(parents=True, exist_ok=True)
    return d


# --------------------------------------------------------------------------- logging
def setup_logging(cfg: dict) -> Path:
    log_dir = results_dir(cfg, "logs")
    log_file = log_dir / f"run_{datetime.now():%Y%m%d_%H%M%S}.log"
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%Y-%m-%d %H:%M:%S")
    LOG.setLevel(logging.INFO)
    LOG.handlers.clear()
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(fmt)
    try:  # Windows consoles may not be UTF-8; never crash on a symbol in a log line
        sys.stdout.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    LOG.addHandler(fh)
    LOG.addHandler(sh)
    LOG.propagate = False
    return log_file


# --------------------------------------------------------------------------- json
class _NpEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        return super().default(o)


def save_json(obj, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, cls=_NpEncoder)
    os.replace(tmp, path)  # atomic, so a crash never leaves half a file


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------------------------- stages
def stage_done_path(cfg: dict, stage: str) -> Path:
    return results_dir(cfg, stage) / "_DONE.json"


def stage_is_done(cfg: dict, stage: str) -> bool:
    return stage_done_path(cfg, stage).exists()


def mark_stage_done(cfg: dict, stage: str, info: dict | None = None) -> None:
    save_json({"finished": datetime.now().isoformat(timespec="seconds"), **(info or {})},
              stage_done_path(cfg, stage))


@contextmanager
def timed(label: str):
    t0 = time.perf_counter()
    LOG.info("START  %s", label)
    try:
        yield
    finally:
        LOG.info("END    %s  (%.1f s)", label, time.perf_counter() - t0)


def fmt_hms(seconds: float) -> str:
    seconds = int(max(seconds, 0))
    return f"{seconds // 3600:d}h{(seconds % 3600) // 60:02d}m{seconds % 60:02d}s"


# --------------------------------------------------------------------------- environment
def environment_info() -> dict:
    import matplotlib
    import pandas
    import scipy
    import sklearn

    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pandas.__version__,
        "scikit-learn": sklearn.__version__,
        "matplotlib": matplotlib.__version__,
    }
    try:
        import seaborn
        info["seaborn"] = seaborn.__version__
    except ImportError:
        pass
    return info


def n_jobs(cfg: dict) -> int:
    nj = cfg["compute"].get("n_jobs", -1)
    if nj is None or nj < 1:
        nj = max(1, (os.cpu_count() or 2) - 2)
    return int(nj)
