"""Resumable, time-budgeted random search with stratified K-fold cross-validation.

Why not RandomizedSearchCV? Two reasons that matter for an overnight run:
  1. Every finished candidate is appended to a CSV immediately, so a crash or reboot
     loses at most the candidate in progress. Re-running resumes where it stopped.
  2. The search stops when its time budget is used up instead of running a fixed
     number of candidates of unknown cost.
Candidates come from sklearn's ParameterSampler with a fixed seed, so the sequence of
candidates is identical on every run and resuming is exact.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.model_selection import ParameterSampler

from .models import SPECS
from .utils import LOG, fmt_hms


def _jsonable(params: dict) -> dict:
    out = {}
    for k, v in params.items():
        if isinstance(v, (np.integer,)):
            v = int(v)
        elif isinstance(v, (np.floating,)):
            v = float(v)
        out[k] = v
    return out


def fit_score(pipe, params: dict, X, y, tr, va):
    est = clone(pipe).set_params(**params)
    t0 = time.perf_counter()
    est.fit(X[tr], y[tr])
    t1 = time.perf_counter()
    acc = float(np.mean(est.predict(X[va]) == y[va]))
    t2 = time.perf_counter()
    return acc, t1 - t0, t2 - t1


def random_search(key: str, pipe, X: np.ndarray, y: np.ndarray, folds: list,
                  out_csv: Path, budget_s: float, max_iter: int, min_iter: int,
                  seed: int, n_jobs: int) -> pd.DataFrame:
    spec = SPECS[key]
    if not spec.space:  # nothing to tune (e.g. LDA): just cross-validate defaults
        candidates = [{}]
    else:
        candidates = [_jsonable(p) for p in ParameterSampler(spec.space, n_iter=max_iter,
                                                             random_state=seed)]
        # list-only spaces can have fewer unique combinations than max_iter
    done = pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame()
    done_ids = set(done["cand_id"]) if len(done) else set()
    spent = float(done["wall_s"].sum()) if len(done) else 0.0
    if done_ids:
        LOG.info("[%s] resuming: %d candidates already done, %s spent",
                 key, len(done_ids), fmt_hms(spent))

    k = len(folds)
    # single-threaded models: run several candidates' folds in parallel processes
    batch = 1 if spec.multithreaded else max(1, math.ceil(n_jobs / k))
    todo = [i for i in range(len(candidates)) if i not in done_ids]
    rows = []

    while todo:
        n_done = len(done_ids)
        if n_done >= min_iter and spent >= budget_s:
            LOG.info("[%s] time budget %s used after %d candidates; stopping search",
                     key, fmt_hms(budget_s), n_done)
            break
        if n_done >= min_iter and n_done > 0:
            per_cand = spent / n_done
            if spent + per_cand * batch > budget_s * 1.05:
                LOG.info("[%s] next batch would exceed budget (%.0f s per candidate); stopping",
                         key, per_cand)
                break
        ids, todo = todo[:batch], todo[batch:]
        t0 = time.perf_counter()
        if spec.multithreaded:
            res = {i: [fit_score(pipe, candidates[i], X, y, tr, va) for tr, va in folds]
                   for i in ids}
        else:
            tasks = [(i, f) for i in ids for f in range(k)]
            out = Parallel(n_jobs=min(n_jobs, len(tasks)))(
                delayed(fit_score)(pipe, candidates[i], X, y, *folds[f]) for i, f in tasks)
            res = {i: [] for i in ids}
            for (i, _), r in zip(tasks, out):
                res[i].append(r)
        wall = time.perf_counter() - t0
        for i in ids:
            accs = [r[0] for r in res[i]]
            row = {"cand_id": i, "params": json.dumps(candidates[i]),
                   "mean_acc": float(np.mean(accs)), "std_acc": float(np.std(accs)),
                   "fit_s": float(np.mean([r[1] for r in res[i]])),
                   "pred_s": float(np.mean([r[2] for r in res[i]])),
                   "wall_s": wall / len(ids)}
            row.update({f"fold{j}": a for j, a in enumerate(accs)})
            rows.append(row)
            pd.DataFrame([row]).to_csv(out_csv, mode="a", header=not out_csv.exists(), index=False)
            done_ids.add(i)
        spent += wall
        best = max([r["mean_acc"] for r in rows] + ([done["mean_acc"].max()] if len(done) else []))
        LOG.info("[%s] %d/%d candidates | last %.4f | best %.4f | spent %s / %s",
                 key, len(done_ids), len(candidates), rows[-1]["mean_acc"], best,
                 fmt_hms(spent), fmt_hms(budget_s))

    return pd.read_csv(out_csv)


def best_params(df: pd.DataFrame) -> tuple[dict, pd.Series]:
    d = df.sort_values(["mean_acc", "std_acc"], ascending=[False, True])
    row = d.iloc[0]
    return json.loads(row["params"]), row


def expand_params(df: pd.DataFrame) -> pd.DataFrame:
    """Turn the JSON params column into one column per hyperparameter (for plots)."""
    p = pd.DataFrame([json.loads(s) for s in df["params"]])
    p.columns = [c.replace("clf__", "") for c in p.columns]
    return pd.concat([df.drop(columns=["params"]).reset_index(drop=True), p], axis=1)
