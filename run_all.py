"""Run the whole AMC pipeline, or selected stages.

    python run_all.py --config configs/quick.yaml              # ~10 min smoke test
    python run_all.py --config configs/full.yaml               # the overnight run
    python run_all.py --config configs/full.yaml --stages explore features
    python run_all.py --config configs/full.yaml --force ablation

Stages that finished are skipped (they leave results/<name>/<stage>/_DONE.json), and
long stages resume inside themselves, so after a crash just run the same command again.
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback

from amc import plots
from amc.data import get_split, load_dataset
from amc.stages import (s01_explore, s02_features, s03_tune, s04_evaluate, s05_ablation,
                        s06_snr, s07_summary)
from amc.utils import (LOG, environment_info, fmt_hms, load_json, mark_stage_done,
                       results_dir, save_json, setup_logging, stage_done_path, stage_is_done)

STAGES = {
    "explore": s01_explore,
    "features": s02_features,
    "tune": s03_tune,
    "evaluate": s04_evaluate,
    "ablation": s05_ablation,
    "snr": s06_snr,
    "summary": s07_summary,
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--stages", nargs="*", default=list(STAGES), choices=list(STAGES))
    ap.add_argument("--force", nargs="*", default=[], choices=list(STAGES),
                    help="re-run these stages even if marked done (partial results inside "
                         "tune/evaluate/ablation/snr are still reused; delete their folders "
                         "to start them from scratch)")
    args = ap.parse_args(argv)

    from amc.utils import load_config
    cfg = load_config(args.config)
    log_file = setup_logging(cfg)
    plots.setup_style()
    LOG.info("Config %s -> results/%s  (log: %s)", args.config, cfg["name"], log_file.name)
    LOG.info("Environment: %s", environment_info())

    ds = load_dataset(cfg)
    tr, te = get_split(cfg, ds)
    ctx = {"ds": ds, "train_idx": tr, "test_idx": te}

    rt_path = results_dir(cfg) / "run_times.json"
    run_times = load_json(rt_path) if rt_path.exists() else {}
    t_all = time.perf_counter()
    for name in args.stages:
        mod = STAGES[name]
        if name != "summary" and stage_is_done(cfg, mod.STAGE) and name not in args.force:
            LOG.info("Stage %-9s already done (%s); skipping", name,
                     stage_done_path(cfg, mod.STAGE).parent.name)
            continue
        LOG.info("=" * 70)
        LOG.info("STAGE %s", name)
        t0 = time.perf_counter()
        try:
            info = mod.run(cfg, ctx)
        except Exception:
            LOG.error("Stage %s failed:\n%s", name, traceback.format_exc())
            LOG.error("Fix the problem and re-run the same command; finished work is kept.")
            return 1
        dt = time.perf_counter() - t0
        run_times[name] = run_times.get(name, 0.0) + dt if name in args.force else dt
        save_json(run_times, rt_path)
        mark_stage_done(cfg, mod.STAGE, {"seconds": dt, **({"info": info} if info else {})})
        LOG.info("Stage %s finished in %s", name, fmt_hms(dt))
    LOG.info("All requested stages finished in %s. See results/%s/SUMMARY.md",
             fmt_hms(time.perf_counter() - t_all), cfg["name"])
    return 0


if __name__ == "__main__":  # required on Windows for joblib worker processes
    sys.exit(main())
