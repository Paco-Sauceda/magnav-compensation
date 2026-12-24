"""Slide-ready figures from results/ (run src/run.py first).

    .venv/bin/python -I src/figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
NAVY, TEAL, ORANGE, GREY = "#0f3b5f", "#13809c", "#e8692e", "#9aa5b1"
plt.rcParams.update({"font.family": "Arial", "font.size": 13, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold",
                     "axes.titlesize": 15, "axes.titlecolor": NAVY, "savefig.dpi": 200})


def rmse(e):
    return float(np.sqrt(np.mean(e**2)))


def main() -> None:
    FIG.mkdir(exist_ok=True)
    P = np.load(RES / "predictions_test.npz")
    m = json.loads((RES / "metrics.json").read_text())
    t = (P["tt"] - P["tt"][0]) / 60  # minutes into the test line
    y = P["y"]

    # 1. The aircraft field depends on heading -----------------------------------
    fig, ax = plt.subplots(figsize=(8, 4.5))
    k = slice(None, None, 10)
    ax.scatter(P["yaw"][k], y[k], s=3, c=TEAL, alpha=0.4, linewidths=0)
    ax.set(xlabel="Aircraft heading (deg)", ylabel="Mag 2 − Mag 1 (nT)", xticks=range(0, 361, 90),
           title="The aircraft's own field changes with heading")
    ax.text(0.01, 0.03, "Test line 1003.08 (Renfrew), 10 Hz, every 10th sample",
            transform=ax.transAxes, fontsize=10, color=GREY)
    fig.tight_layout(); fig.savefig(FIG / "fig1_interference_vs_heading.png"); plt.close(fig)

    # 2. A 10-minute window with turns: before / after compensation --------------
    yaw = np.unwrap(np.deg2rad(P["yaw"]))
    w = 6000  # 10 min at 10 Hz
    i0 = int(np.argmax([np.ptp(yaw[i:i + w]) for i in range(0, len(t) - w, 300)]) * 300)
    s = slice(i0, i0 + w)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True,
                                 gridspec_kw={"height_ratios": [1.4, 1]})
    a1.plot(t[s], P["mag1"][s], color=NAVY, lw=2.2, label="Mag 1 tail reference")
    a1.plot(t[s], (P["mag2"] - P["tl"])[s], color=ORANGE, lw=1.2, label="Mag 2, Tolles–Lawson")
    a1.plot(t[s], (P["mag2"] - P["hybrid"])[s], color=TEAL, lw=1.2, label="Mag 2, TL + neural net")
    a1.set(ylabel="Field (nT)", title="Held-out flight line: compensated Mag 2 vs tail reference")
    a1.legend(loc="upper left", fontsize=10, ncol=2, frameon=False)
    lo, hi = np.percentile(P["mag1"][s], [0, 100])
    a1.set_ylim(lo - 400, hi + 400)
    for key, col, lab in [("tl", ORANGE, "Tolles–Lawson"), ("hybrid", TEAL, "TL + neural net")]:
        e = (y - P[key])[s]
        a2.plot(t[s], e, color=col, lw=1, label=f"{lab}  (RMSE here {rmse(e):.0f} nT)")
    a2.axhline(0, color=NAVY, lw=0.8)
    a2.set(xlabel="Minutes into test line", ylabel="Error (nT)")
    a2.legend(loc="upper left", fontsize=10, frameon=False)
    fig.tight_layout(); fig.savefig(FIG / "fig2_test_window.png"); plt.close(fig)

    # 3. RMSE summary -------------------------------------------------------------
    r = m["results_rmse_nT"]
    names = ["Offset only", "Tolles-Lawson", "Neural net", "Tolles-Lawson + NN"]
    vals = [r[n]["test"] for n in names]
    seeds = {"Neural net": m["direct"]["test_rmse_per_seed"],
             "Tolles-Lawson + NN": m["residual"]["test_rmse_per_seed"]}
    fig, ax = plt.subplots(figsize=(9, 4.5))
    cols = [GREY, ORANGE, NAVY, TEAL]
    bars = ax.barh(names[::-1], vals[::-1], color=cols[::-1], height=0.6)
    for b, n, v in zip(bars, names[::-1], vals[::-1]):
        txt = f"{v:.0f} nT"
        if n in seeds:
            txt += f"   (5 seeds: {min(seeds[n]):.0f}–{max(seeds[n]):.0f})"
        ax.text(v + 12, b.get_y() + b.get_height() / 2, txt, va="center", fontsize=12, color=NAVY)
    ax.set(xlabel="RMSE vs Mag 1 on held-out line 1003.08 (nT, lower is better)",
           xlim=(0, max(vals) * 1.45), title="Removing the aircraft's field from Mag 2")
    fig.tight_layout(); fig.savefig(FIG / "fig3_rmse.png"); plt.close(fig)
    print("wrote", sorted(p.name for p in FIG.glob("*.png")))


if __name__ == "__main__":
    main()
