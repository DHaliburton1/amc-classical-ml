"""Stage 01 - dataset analysis (report section 4.1). Uses only the raw data; no models."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .. import plots as P
from ..utils import LOG, results_dir, save_json

STAGE = "01_explore"


def run(cfg: dict, ctx: dict) -> dict:
    ds, tr, te = ctx["ds"], ctx["train_idx"], ctx["test_idx"]
    out = results_dir(cfg, STAGE)
    rng = np.random.default_rng(cfg["seed"])
    mods, snrs = ds.mods, ds.snrs
    x = ds.iq

    # --- counts per (mod, SNR), overall and per split
    counts = pd.crosstab(pd.Categorical([mods[i] for i in ds.y], mods), ds.snr)
    P.heatmap(counts.to_numpy(float), mods, snrs, "Records per modulation and SNR",
              out / "counts_mod_snr", vmin=0, vmax=float(counts.to_numpy().max()), fmt=".0f",
              xlabel="SNR (dB)", cbar_label="Records")
    split_tab = pd.DataFrame({
        "train": np.bincount(ds.y[tr], minlength=len(mods)),
        "test": np.bincount(ds.y[te], minlength=len(mods))}, index=mods)
    split_tab.to_csv(out / "split_counts.csv")
    summary = {"n_records": int(len(ds.y)), "n_train": int(len(tr)), "n_test": int(len(te)),
               "classes": mods, "snrs": snrs, "samples_per_record": int(ds.X.shape[2])}

    # --- record power vs SNR (is the data power-normalized? does power leak SNR?)
    pw = np.mean(np.abs(x) ** 2, axis=1)
    pw_tab = pd.DataFrame({"snr": ds.snr, "power": pw}).groupby("snr")["power"].describe()
    pw_tab.to_csv(out / "power_by_snr.csv")
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.plot(pw_tab.index, pw_tab["50%"], marker="o", color=P.CATEGORICAL[0], label="median")
    ax.fill_between(pw_tab.index, pw_tab["25%"], pw_tab["75%"], color=P.CATEGORICAL[0],
                    alpha=0.2, linewidth=0, label="IQR")
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("Mean |x|² per record")
    ax.set_title("Record power vs SNR (all classes)")
    ax.legend()
    P.save(fig, out / "power_vs_snr")
    summary["power_median_by_snr"] = pw_tab["50%"].round(6).to_dict()

    def pick(mod_i, snr, k=1):
        idx = np.where((ds.y == mod_i) & (ds.snr == snr))[0]
        return rng.choice(idx, size=min(k, len(idx)), replace=False)

    hi = max(snrs)
    # --- example time series at the highest SNR (small multiples, 11 panels)
    fig, axes = plt.subplots(4, 3, figsize=(10, 8), sharex=True)
    for i, m in enumerate(mods):
        ax = axes.flat[i]
        r = pick(i, hi)[0]
        ax.plot(ds.X[r, 0], color=P.CATEGORICAL[0], lw=1.2, label="I")
        ax.plot(ds.X[r, 1], color=P.CATEGORICAL[1], lw=1.2, label="Q")
        ax.set_title(m)
    axes.flat[0].legend(loc="upper right", fontsize=7)
    for ax in axes.flat[len(mods):]:
        ax.axis("off")
    fig.suptitle(f"Example I/Q time series at {hi} dB SNR", fontweight="bold")
    fig.supxlabel("Sample index")
    P.save(fig, out / "iq_timeseries_high_snr")

    # --- constellations: rows = classes, cols = selected SNRs
    csnrs = [s for s in cfg["explore"]["constellation_snrs"] if s in snrs]
    # One record per panel: records have independent random phase offsets, so pooling
    # several records would smear every constellation into a ring.
    nrec = cfg["explore"].get("records_per_constellation", 1)
    fig, axes = plt.subplots(len(mods), len(csnrs), figsize=(1.6 * len(csnrs), 1.6 * len(mods)),
                             gridspec_kw={"wspace": 0.05, "hspace": 0.05})
    for i, m in enumerate(mods):
        for j, s in enumerate(csnrs):
            ax = axes[i, j]
            for r in pick(i, s, nrec):
                z = x[r] / np.sqrt(np.mean(np.abs(x[r]) ** 2))
                ax.scatter(z.real, z.imag, s=5, color=P.CATEGORICAL[0], alpha=0.7, linewidths=0)
            ax.set_xlim(-2.5, 2.5)
            ax.set_ylim(-2.5, 2.5)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color(P.GRID)
            ax.set_aspect("equal")
            if i == 0:
                ax.set_title(f"{s} dB")
            if j == 0:
                ax.set_ylabel(m, rotation=0, ha="right", va="center", fontsize=9)
    fig.suptitle(f"Constellations ({nrec} record per panel, 128 samples, power-normalized)",
                 fontweight="bold", y=0.905)
    P.save(fig, out / "constellations")

    # --- average PSD per class at high SNR (heatmap: class x frequency)
    nfft = 128
    psd_rows = []
    for i, m in enumerate(mods):
        idx = np.where((ds.y == i) & (ds.snr == hi))[0]
        xs = x[idx] / np.sqrt(np.mean(np.abs(x[idx]) ** 2, axis=1, keepdims=True))
        S = np.fft.fftshift(np.abs(np.fft.fft(xs * np.hanning(128), n=nfft, axis=1)) ** 2, axes=1)
        psd_rows.append(10 * np.log10(S.mean(axis=0) + 1e-12))
    psd = np.array(psd_rows)
    psd -= psd.max(axis=1, keepdims=True)
    freqs = np.fft.fftshift(np.fft.fftfreq(nfft))
    fig, axes = plt.subplots(4, 3, figsize=(10, 7.5), sharex=True, sharey=True)
    for i, m in enumerate(mods):
        ax = axes.flat[i]
        ax.plot(freqs, psd[i], color=P.CATEGORICAL[0], lw=1.5)
        ax.set_title(m)
        ax.set_ylim(-40, 3)
    for ax in axes.flat[len(mods):]:
        ax.axis("off")
    fig.supxlabel("Normalized frequency (cycles/sample)")
    fig.supylabel("Average PSD (dB rel. peak)")
    fig.suptitle(f"Average power spectrum per class at {hi} dB", fontweight="bold")
    P.save(fig, out / "psd_per_class_high_snr",
           pd.DataFrame(psd.T, index=pd.Index(freqs, name="freq"), columns=mods))

    # --- envelope histograms at high SNR
    fig, axes = plt.subplots(4, 3, figsize=(10, 7.5), sharex=True)
    for i, m in enumerate(mods):
        idx = np.where((ds.y == i) & (ds.snr == hi))[0]
        a = np.abs(x[idx])
        a = (a / a.mean(axis=1, keepdims=True)).ravel()
        ax = axes.flat[i]
        ax.hist(a, bins=60, range=(0, 3), color=P.CATEGORICAL[0], density=True)
        ax.set_title(m)
    for ax in axes.flat[len(mods):]:
        ax.axis("off")
    fig.supxlabel("Normalized amplitude |x| / mean|x|")
    fig.suptitle(f"Envelope distribution per class at {hi} dB", fontweight="bold")
    P.save(fig, out / "envelope_hist_high_snr")

    save_json(summary, out / "summary.json")
    LOG.info("Explore: %s", {k: summary[k] for k in ("n_records", "n_train", "n_test")})
    return summary
