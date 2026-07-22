"""
少样本校准 v3b（加速+可断点续跑）：自适应选模 / 投票融合

同一 (target, seed, n) 只训练一次候选模型，再派生 ea_csp_bal / adaptive / vote。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mne.decoding import CSP
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, cohen_kappa_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import GDF_CSP_COMPONENTS, GDF_DIR, OUTPUTS_DIR, RANDOM_STATE
from src.euclidean_alignment import apply_alignment, mean_covariance
from src.gdf_loader import subject_to_gdf_path
from src.gdf_preprocessing import load_mi_epochs_flexible

OUT_DIR = OUTPUTS_DIR / "experiments" / "fewshot_calibration_v3b"
UNIFIED = {"bandpass": (8.0, 30.0), "tmin": 0.5, "tmax": 2.5, "car": False}
ALL_SUBJECTS = [f"A{i:02d}" for i in range(1, 10)]
TARGET_WEIGHT = 15.0
TOP_K = 4


def load_subject(subject: str):
    path = subject_to_gdf_path(subject, session="T", gdf_dir=GDF_DIR)
    X, y, _, _, _ = load_mi_epochs_flexible(
        path, tmin=UNIFIED["tmin"], tmax=UNIFIED["tmax"],
        bandpass=UNIFIED["bandpass"], apply_car_ref=UNIFIED["car"],
    )
    return X, y


def split_cal_test(X, y, seed):
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
    a, b = next(sss.split(X, y))
    return X[a], y[a], X[b], y[b]


def sample_n(X, y, n, seed):
    if n <= 0:
        return np.empty((0, *X.shape[1:])), np.empty(0, dtype=int)
    sss = StratifiedShuffleSplit(n_splits=1, train_size=n, random_state=seed)
    idx, _ = next(sss.split(X, y))
    return X[idx], y[idx]


def precompute_ea(data):
    out = {}
    for s, (X, y) in data.items():
        R = mean_covariance(X)
        out[s] = (apply_alignment(X, R), y, R)
    return out


def select_sources(refs, sources, R_t, k=TOP_K):
    scored = sorted(
        ((s, float(np.linalg.norm(refs[s] - R_t, ord="fro"))) for s in sources),
        key=lambda x: x[1],
    )
    return [s for s, _ in scored[:k]]


def bal_w(n_src, n_ft):
    if n_ft <= 0:
        return None
    tw = max(TARGET_WEIGHT, n_src / float(n_ft))
    return np.concatenate([np.ones(n_src), np.full(n_ft, tw)])


def pred_csp(X_tr, y_tr, X_te, w=None):
    csp = CSP(n_components=GDF_CSP_COMPONENTS, reg="ledoit_wolf", log=True)
    Ft = csp.fit_transform(X_tr, y_tr)
    sc = StandardScaler()
    Ft = sc.fit_transform(Ft)
    clf = SVC(kernel="rbf", random_state=RANDOM_STATE, class_weight="balanced")
    if w is None:
        clf.fit(Ft, y_tr)
    else:
        clf.fit(Ft, y_tr, sample_weight=w)
    return clf.predict(sc.transform(csp.transform(X_te)))


def pred_riem(X_tr, y_tr, X_te, w=None):
    cov = Covariances(estimator="lwf")
    ts = TangentSpace()
    Ftr = ts.fit_transform(cov.fit_transform(X_tr))
    Fte = ts.transform(cov.transform(X_te))
    sc = StandardScaler()
    Ftr = sc.fit_transform(Ftr)
    Fte = sc.transform(Fte)
    if w is not None:
        reps = np.clip(np.round(w).astype(int), 1, 30)
        idx = np.repeat(np.arange(len(y_tr)), reps)
        Ftr, y_tr = Ftr[idx], y_tr[idx]
    clf = LinearDiscriminantAnalysis()
    clf.fit(Ftr, y_tr)
    return clf.predict(Fte)


def majority_vote(preds_list):
    stacked = np.stack(preds_list, axis=0)
    out = []
    for i in range(stacked.shape[1]):
        vals, cnts = np.unique(stacked[:, i], return_counts=True)
        out.append(vals[np.argmax(cnts)])
    return np.asarray(out)


def train_cands(ea_cache, sources_all, X_ft_raw, y_ft, X_eval_raw):
    if len(y_ft) > 0:
        R_t = mean_covariance(X_ft_raw)
    else:
        R_t = mean_covariance(X_eval_raw)
    X_ft = apply_alignment(X_ft_raw, R_t) if len(y_ft) else X_ft_raw
    X_ev = apply_alignment(X_eval_raw, R_t)
    refs = {s: ea_cache[s][2] for s in sources_all}
    srcs4 = select_sources(refs, sources_all, R_t)

    def stack(srcs):
        return (
            np.concatenate([ea_cache[s][0] for s in srcs]),
            np.concatenate([ea_cache[s][1] for s in srcs]),
        )

    cands = {}
    Xs, ys = stack(sources_all)
    Xtr = np.concatenate([Xs, X_ft]) if len(y_ft) else Xs
    ytr = np.concatenate([ys, y_ft]) if len(y_ft) else ys
    w = bal_w(len(ys), len(y_ft))
    cands["ea_csp_bal"] = pred_csp(Xtr, ytr, X_ev, w)

    Xs, ys = stack(srcs4)
    Xtr = np.concatenate([Xs, X_ft]) if len(y_ft) else Xs
    ytr = np.concatenate([ys, y_ft]) if len(y_ft) else ys
    w = bal_w(len(ys), len(y_ft))
    cands["sel_csp_bal"] = pred_csp(Xtr, ytr, X_ev, w)
    cands["sel_riem_lda"] = pred_riem(Xtr, ytr, X_ev, w)

    if len(y_ft) >= 20:
        cands["target_only"] = pred_csp(X_ft, y_ft, X_ev, None)
    return cands


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_list", default="0,20,40,80")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--methods", default="ea_csp_bal,adaptive,vote")
    args = parser.parse_args()
    n_list = [int(x) for x in args.n_list.split(",")]
    methods = [m.strip() for m in args.methods.split(",")]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_path = OUT_DIR / "fewshot_v3b_raw.csv"

    print("=" * 60)
    print("  Few-shot v3b fast + resume")
    print(f"  methods={methods} n={n_list} seeds={args.seeds}")
    print("=" * 60)

    data = {s: load_subject(s) for s in ALL_SUBJECTS}
    for s in ALL_SUBJECTS:
        print(f"  loaded {s}: {len(data[s][1])}")
    ea_cache = precompute_ea(data)

    rows = []
    done = set()
    if raw_path.exists():
        prev = pd.read_csv(raw_path)
        rows = prev.to_dict("records")
        done = {(r["target"], r["method"], int(r["n_cal"]), int(r["seed"])) for r in rows}
        print(f"Resume: {len(done)} rows")

    for target in ALL_SUBJECTS:
        sources = [s for s in ALL_SUBJECTS if s != target]
        print(f"\n----- {target} -----")
        for si in range(args.seeds):
            seed = RANDOM_STATE + si * 17
            X_cal, y_cal, X_te, y_te = split_cal_test(
                data[target][0], data[target][1], seed
            )
            for n in n_list:
                if n > len(y_cal):
                    continue
                # skip if all methods done for this split
                if all((target, m, n, seed) in done for m in methods):
                    continue

                X_ft, y_ft = sample_n(X_cal, y_cal, n, seed)
                t0 = time.time()

                # base predictions on test (once)
                cands_te = train_cands(ea_cache, sources, X_ft, y_ft, X_te)

                # adaptive: select on cal holdout, then use that name on test cands
                if "adaptive" in methods and (target, "adaptive", n, seed) not in done:
                    if len(y_ft) < 20:
                        chosen = "ea_csp_bal"
                    else:
                        sss = StratifiedShuffleSplit(
                            n_splits=1, test_size=0.3, random_state=seed + 99
                        )
                        fi, vi = next(sss.split(X_ft, y_ft))
                        cands_val = train_cands(
                            ea_cache, sources, X_ft[fi], y_ft[fi], X_ft[vi]
                        )
                        scores = {
                            k: float(accuracy_score(y_ft[vi], p))
                            for k, p in cands_val.items()
                        }
                        chosen = max(scores, key=scores.get)
                    pred = cands_te[chosen]
                    rows.append({
                        "target": target, "method": "adaptive", "chosen": chosen,
                        "n_cal": n, "seed": seed,
                        "accuracy": float(accuracy_score(y_te, pred)),
                        "kappa": float(cohen_kappa_score(y_te, pred)),
                        "elapsed_sec": round(time.time() - t0, 1),
                    })
                    done.add((target, "adaptive", n, seed))
                    print(
                        f"  {target} | adaptive  | n={n:2d} | "
                        f"acc={rows[-1]['accuracy']:.1%} | ->{chosen}",
                        flush=True,
                    )

                if "ea_csp_bal" in methods and (target, "ea_csp_bal", n, seed) not in done:
                    pred = cands_te["ea_csp_bal"]
                    rows.append({
                        "target": target, "method": "ea_csp_bal", "chosen": "ea_csp_bal",
                        "n_cal": n, "seed": seed,
                        "accuracy": float(accuracy_score(y_te, pred)),
                        "kappa": float(cohen_kappa_score(y_te, pred)),
                        "elapsed_sec": round(time.time() - t0, 1),
                    })
                    done.add((target, "ea_csp_bal", n, seed))
                    print(
                        f"  {target} | ea_csp_bal | n={n:2d} | "
                        f"acc={rows[-1]['accuracy']:.1%}",
                        flush=True,
                    )

                if "vote" in methods and (target, "vote", n, seed) not in done:
                    names = [k for k in ("ea_csp_bal", "sel_csp_bal", "sel_riem_lda") if k in cands_te]
                    if "target_only" in cands_te:
                        names.append("target_only")
                    pred = majority_vote([cands_te[k] for k in names])
                    rows.append({
                        "target": target, "method": "vote", "chosen": "+".join(names),
                        "n_cal": n, "seed": seed,
                        "accuracy": float(accuracy_score(y_te, pred)),
                        "kappa": float(cohen_kappa_score(y_te, pred)),
                        "elapsed_sec": round(time.time() - t0, 1),
                    })
                    done.add((target, "vote", n, seed))
                    print(
                        f"  {target} | vote      | n={n:2d} | "
                        f"acc={rows[-1]['accuracy']:.1%}",
                        flush=True,
                    )

                print(f"    split {time.time()-t0:.1f}s", flush=True)

        pd.DataFrame(rows).to_csv(raw_path, index=False)
        print(f"  checkpoint {len(rows)} rows", flush=True)

    raw = pd.DataFrame(rows)
    summary = (
        raw.groupby(["target", "method", "n_cal"], as_index=False)
        .agg(accuracy_mean=("accuracy", "mean"), accuracy_std=("accuracy", "std"),
             kappa_mean=("kappa", "mean"))
    )
    overall = (
        summary.groupby(["method", "n_cal"], as_index=False)
        .agg(accuracy_mean=("accuracy_mean", "mean"),
             accuracy_std=("accuracy_mean", "std"))
    )
    summary.to_csv(OUT_DIR / "fewshot_v3b_summary.csv", index=False)
    overall.to_csv(OUT_DIR / "fewshot_v3b_overall.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    for method in methods:
        o = overall[overall["method"] == method].sort_values("n_cal")
        ax.errorbar(
            o["n_cal"], o["accuracy_mean"] * 100,
            yerr=o["accuracy_std"].fillna(0) * 100,
            marker="o", capsize=3, label=method, linewidth=2,
        )
    ax.axhline(53.9, color="black", ls="--", alpha=0.6, label="v2 best 53.9%")
    ax.axhline(25, color="gray", ls=":")
    ax.set_ylim(0, 100)
    ax.set_xlabel("n")
    ax.set_ylabel("Acc %")
    ax.set_title("Few-shot v3b: adaptive / vote")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fewshot_v3b_curves.png", dpi=150)
    plt.close()

    lines = ["Few-shot v3b Report", "=" * 40]
    for method in methods:
        lines.append(f"\n[{method}]")
        for _, r in overall[overall.method == method].sort_values("n_cal").iterrows():
            lines.append(
                f"  n={int(r.n_cal):2d}: {r.accuracy_mean:.1%} ± {r.accuracy_std:.1%}"
            )
    report = "\n".join(lines)
    (OUT_DIR / "fewshot_v3b_report.txt").write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"Saved {OUT_DIR}")


if __name__ == "__main__":
    main()
