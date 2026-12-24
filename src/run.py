"""Train and evaluate every method; write results/metrics.json and test-line predictions.

Model selection uses ONLY the validation block (last 20 % of line 1003.04).
The test line (1003.08, Renfrew) is touched once, at the end.

    .venv/bin/python -I src/run.py
"""
from __future__ import annotations

import itertools
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
import magnav as M  # noqa: E402

warnings.filterwarnings("ignore", category=ConvergenceWarning)
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "Flt1003_train.h5"
OUT = ROOT / "results"
SEEDS = [0, 1, 2, 3, 4]


def fit_mlp(X, t, tr, hidden, alpha, seed):
    tm, ts = t[tr].mean(), t[tr].std()
    m = MLPRegressor(hidden_layer_sizes=hidden, alpha=alpha, max_iter=60, batch_size=256,
                     learning_rate_init=1e-3, random_state=seed)
    m.fit(X[tr], (t[tr] - tm) / ts)
    return m.predict(X) * ts + tm


def main() -> None:
    OUT.mkdir(exist_ok=True)
    d = M.load(str(DATA))
    mask = M.clean_mask(d)
    S = M.splits(d, mask)
    y = d["mag_2_uc"] - d["mag_1_c"]
    tr, va, te = S["train"], S["val"], S["test"]
    score = lambda p: {k: round(M.rmse((y - p)[S[k]]), 1) for k in S}  # noqa: E731
    log = {"samples": {k: int(v.sum()) for k, v in S.items()},
           "dropped_samples": int((~mask).sum())}

    # 1. Offset only -----------------------------------------------------------
    p_off = np.full_like(y, y[tr].mean())
    results = {"Offset only": score(p_off)}

    # 2. Tolles-Lawson: choose fluxgate and ridge on validation -----------------
    best = None
    for fl, lam in itertools.product("abcd", [0.0, 1e-6, 1e-4, 1e-2]):
        A = M.tl_terms(d[f"flux_{fl}_x"], d[f"flux_{fl}_y"], d[f"flux_{fl}_z"])
        w, ym, mu, sd = M.ridge_fit(A[tr], y[tr], lam)
        p = M.ridge_predict(A, w, ym, mu, sd)
        v = M.rmse((y - p)[va])
        if best is None or v < best[0]:
            best = (v, fl, lam, A, p)
    _, fl, lam, A, p_tl = best
    results["Tolles-Lawson"] = score(p_tl)
    log["tl"] = {"fluxgate": f"flux_{fl}", "ridge": lam}

    # 3./4. Neural nets: grid on validation, then 5 seeds of the winner ----------
    E, enames = M.extra_features(d)
    att = [i for i, n in enumerate(enames) if not n.startswith(("cur_", "vol_"))]
    feats = {"TL terms + attitude": np.hstack([A, E[:, att]]),
             "TL terms + attitude + currents/voltages": np.hstack([A, E])}
    grid = list(itertools.product(feats, [(32,), (64, 32), (128, 64)], [1e-3, 1e-2, 1e-1]))
    for mode, label in [("direct", "Neural net"), ("residual", "Tolles-Lawson + NN")]:
        target = y if mode == "direct" else y - p_tl
        base = 0 if mode == "direct" else p_tl
        trials = []
        for fname, hidden, alpha in grid:
            X = StandardScaler().fit(feats[fname][tr]).transform(feats[fname])
            t0 = time.time()
            p = fit_mlp(X, target, tr, hidden, alpha, seed=0) + base
            trials.append({"features": fname, "hidden": hidden, "alpha": alpha, **score(p)})
            print(f"{label:20s} {fname:42s} {str(hidden):10s} a={alpha:<6} "
                  f"val={trials[-1]['val']:7.1f}  ({time.time() - t0:.0f}s)", flush=True)
        win = min(trials, key=lambda r: r["val"])
        X = StandardScaler().fit(feats[win["features"]][tr]).transform(feats[win["features"]])
        preds = [fit_mlp(X, target, tr, win["hidden"], win["alpha"], s) + base for s in SEEDS]
        per_seed = [score(p) for p in preds]
        p_ens = np.mean(preds, axis=0)
        results[label] = score(p_ens)  # ensemble of 5 seeds
        log[mode] = {"winner": {k: win[k] for k in ("features", "hidden", "alpha")},
                     "test_rmse_per_seed": [r["test"] for r in per_seed],
                     "grid": trials}
        if mode == "direct":
            p_nn = p_ens
        else:
            p_hyb = p_ens

    log["results_rmse_nT"] = results
    (OUT / "metrics.json").write_text(json.dumps(log, indent=2))
    np.savez_compressed(OUT / "predictions_test.npz",
                        tt=d["tt"][te], yaw=d["ins_yaw"][te], y=y[te],
                        offset=p_off[te], tl=p_tl[te], nn=p_nn[te], hybrid=p_hyb[te],
                        mag1=d["mag_1_c"][te], mag2=d["mag_2_uc"][te])
    print("\nRMSE (nT) vs Mag 1 reference")
    print(f"{'method':22s} {'train':>8s} {'val':>8s} {'test':>8s}")
    for k, r in results.items():
        print(f"{k:22s} {r['train']:8.1f} {r['val']:8.1f} {r['test']:8.1f}")


if __name__ == "__main__":
    main()
