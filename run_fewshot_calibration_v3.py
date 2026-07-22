"""
少样本校准曲线 v3（加速版）：Riemannian + 源域筛选

相对 v2（EA+CSP+加权 → n=40 ≈ 53.9%）：
  1. 目标权重再平衡（balance）
  2. EA + Riemannian 切空间 + LDA
  3. Top-K 源域协方差相似度筛选

用法:
    python run_fewshot_calibration_v3.py
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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

OUT_DIR = OUTPUTS_DIR / "experiments" / "fewshot_calibration_v3"

UNIFIED = {"bandpass": (8.0, 30.0), "tmin": 0.5, "tmax": 2.5, "car": False}
ALL_SUBJECTS = [f"A{i:02d}" for i in range(1, 10)]
TEST_RATIO = 0.5
TARGET_WEIGHT = 15.0
TOP_K_SOURCES = 4


def load_subject(subject: str) -> Tuple[np.ndarray, np.ndarray]:
    path = subject_to_gdf_path(subject, session="T", gdf_dir=GDF_DIR)
    X, y, _, _, _ = load_mi_epochs_flexible(
        path,
        tmin=UNIFIED["tmin"],
        tmax=UNIFIED["tmax"],
        bandpass=UNIFIED["bandpass"],
        apply_car_ref=UNIFIED["car"],
    )
    return X, y


def split_cal_test(X, y, seed: int):
    sss = StratifiedShuffleSplit(n_splits=1, test_size=TEST_RATIO, random_state=seed)
    cal_idx, test_idx = next(sss.split(X, y))
    return X[cal_idx], y[cal_idx], X[test_idx], y[test_idx]


def sample_n_shots(X_cal, y_cal, n: int, seed: int):
    if n <= 0:
        return np.empty((0, *X_cal.shape[1:])), np.empty(0, dtype=int)
    sss = StratifiedShuffleSplit(n_splits=1, train_size=n, random_state=seed)
    idx, _ = next(sss.split(X_cal, y_cal))
    return X_cal[idx], y_cal[idx]


def cov_distance(R1: np.ndarray, R2: np.ndarray) -> float:
    return float(np.linalg.norm(R1 - R2, ord="fro"))


def select_sources(
    refs_src: Dict[str, np.ndarray],
    sources: List[str],
    R_target: np.ndarray,
    top_k: int = TOP_K_SOURCES,
) -> List[str]:
    scored = [(s, cov_distance(refs_src[s], R_target)) for s in sources]
    scored.sort(key=lambda x: x[1])
    return [s for s, _ in scored[: min(top_k, len(scored))]]


def precompute_ea(data: Dict[str, Tuple[np.ndarray, np.ndarray]]) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """每人：原始 X,y + 自身 EA 后 X_ea + 参考协方差。"""
    out = {}
    for s, (X, y) in data.items():
        R = mean_covariance(X)
        out[s] = (apply_alignment(X, R), y, R)
    return out


def stack_sources(ea_cache, sources: List[str]):
    Xs = np.concatenate([ea_cache[s][0] for s in sources])
    ys = np.concatenate([ea_cache[s][1] for s in sources])
    return Xs, ys


def balance_weights(n_src: int, n_ft: int) -> Optional[np.ndarray]:
    if n_ft <= 0:
        return None
    tw = max(TARGET_WEIGHT, n_src / float(n_ft))
    return np.concatenate([np.ones(n_src), np.full(n_ft, tw)])


def fit_csp_svm(X_tr, y_tr, X_te, w=None):
    csp = CSP(n_components=GDF_CSP_COMPONENTS, reg="ledoit_wolf", log=True)
    feats = csp.fit_transform(X_tr, y_tr)
    scaler = StandardScaler()
    feats = scaler.fit_transform(feats)
    clf = SVC(kernel="rbf", random_state=RANDOM_STATE, class_weight="balanced")
    if w is None:
        clf.fit(feats, y_tr)
    else:
        clf.fit(feats, y_tr, sample_weight=w)
    return clf.predict(scaler.transform(csp.transform(X_te)))


def fit_riemann_lda(X_tr, y_tr, X_te, w=None):
    cov = Covariances(estimator="lwf")
    ts = TangentSpace()
    F_tr = ts.fit_transform(cov.fit_transform(X_tr))
    F_te = ts.transform(cov.transform(X_te))
    scaler = StandardScaler()
    F_tr = scaler.fit_transform(F_tr)
    F_te = scaler.transform(F_te)

    if w is not None:
        reps = np.clip(np.round(w).astype(int), 1, 30)
        idx = np.repeat(np.arange(len(y_tr)), reps)
        F_fit, y_fit = F_tr[idx], y_tr[idx]
    else:
        F_fit, y_fit = F_tr, y_tr

    clf = LinearDiscriminantAnalysis()
    clf.fit(F_fit, y_fit)
    return clf.predict(F_te)


def run_methods_for_split(
    methods: List[str],
    ea_cache,
    sources_all: List[str],
    target: str,
    X_ft_raw: np.ndarray,
    y_ft: np.ndarray,
    X_test_raw: np.ndarray,
    y_test: np.ndarray,
):
    """同一 split 上跑多个方法，复用目标 EA。"""
    if len(y_ft) > 0:
        R_t = mean_covariance(X_ft_raw)
    else:
        R_t = mean_covariance(X_test_raw)
    X_ft_ea = apply_alignment(X_ft_raw, R_t) if len(y_ft) else X_ft_raw
    X_test_ea = apply_alignment(X_test_raw, R_t)

    refs_src = {s: ea_cache[s][2] for s in sources_all}
    results = {}

    for method in methods:
        if method.startswith("sel_"):
            srcs = select_sources(refs_src, sources_all, R_t, TOP_K_SOURCES)
        else:
            srcs = sources_all

        X_src, y_src = stack_sources(ea_cache, srcs)
        if len(y_ft):
            X_tr = np.concatenate([X_src, X_ft_ea])
            y_tr = np.concatenate([y_src, y_ft])
        else:
            X_tr, y_tr = X_src, y_src
        w = balance_weights(len(y_src), len(y_ft))

        if method in ("ea_csp_bal", "sel_csp_bal"):
            pred = fit_csp_svm(X_tr, y_tr, X_test_ea, w)
        elif method in ("ea_riem_lda", "sel_riem_lda"):
            pred = fit_riemann_lda(X_tr, y_tr, X_test_ea, w)
        else:
            raise ValueError(method)

        results[method] = {
            "accuracy": float(accuracy_score(y_test, pred)),
            "kappa": float(cohen_kappa_score(y_test, pred)),
            "n_sources": len(srcs),
        }
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subjects", default="all")
    parser.add_argument("--n_list", default="0,10,20,40")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument(
        "--methods",
        default="ea_csp_bal,ea_riem_lda,sel_riem_lda,sel_csp_bal",
    )
    args = parser.parse_args()

    subjects = ALL_SUBJECTS if args.subjects == "all" else [
        s.strip().upper() for s in args.subjects.split(",")
    ]
    n_list = [int(x) for x in args.n_list.split(",")]
    methods = [m.strip() for m in args.methods.split(",")]
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # fresh run: remove partial from aborted job
    for p in OUT_DIR.glob("fewshot_v3_*"):
        if p.suffix in {".csv", ".txt", ".png"}:
            p.unlink(missing_ok=True)

    print("=" * 60)
    print("  Few-shot Calibration v3 (fast)")
    print(f"  methods={methods}  n={n_list}  seeds={args.seeds}")
    print("=" * 60)

    data = {}
    for s in ALL_SUBJECTS:
        data[s] = load_subject(s)
        print(f"  loaded {s}: {len(data[s][1])} trials")

    print("  Precomputing EA per subject...")
    ea_cache = precompute_ea(data)

    rows = []
    for target in subjects:
        sources_all = [s for s in ALL_SUBJECTS if s != target]
        print(f"\n----- Target {target} -----")
        for seed_i in range(args.seeds):
            seed = RANDOM_STATE + seed_i * 17
            X_cal, y_cal, X_test, y_test = split_cal_test(
                data[target][0], data[target][1], seed
            )
            for n in n_list:
                if n > len(y_cal):
                    continue
                X_ft, y_ft = sample_n_shots(X_cal, y_cal, n, seed)
                t0 = time.time()
                res = run_methods_for_split(
                    methods, ea_cache, sources_all, target,
                    X_ft, y_ft, X_test, y_test,
                )
                elapsed = round(time.time() - t0, 1)
                for method, m in res.items():
                    rows.append({
                        "target": target,
                        "method": method,
                        "n_cal": n,
                        "seed": seed,
                        "accuracy": m["accuracy"],
                        "kappa": m["kappa"],
                        "n_sources": m["n_sources"],
                        "elapsed_sec": elapsed,
                    })
                    print(
                        f"  {target} | {method:12s} | n={n:2d} | "
                        f"acc={m['accuracy']:.1%} | src={m['n_sources']}",
                        flush=True,
                    )
                print(f"    (split {elapsed}s)", flush=True)

        pd.DataFrame(rows).to_csv(OUT_DIR / "fewshot_v3_raw.csv", index=False)
        print(f"  checkpoint ({len(rows)} rows)", flush=True)

    raw = pd.DataFrame(rows)
    raw.to_csv(OUT_DIR / "fewshot_v3_raw.csv", index=False)

    summary = (
        raw.groupby(["target", "method", "n_cal"], as_index=False)
        .agg(
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            kappa_mean=("kappa", "mean"),
        )
    )
    summary.to_csv(OUT_DIR / "fewshot_v3_summary.csv", index=False)

    overall = (
        summary.groupby(["method", "n_cal"], as_index=False)
        .agg(
            accuracy_mean=("accuracy_mean", "mean"),
            accuracy_std=("accuracy_mean", "std"),
        )
    )
    overall.to_csv(OUT_DIR / "fewshot_v3_overall.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 5))
    for method in methods:
        o = overall[overall["method"] == method].sort_values("n_cal")
        if o.empty:
            continue
        ax.errorbar(
            o["n_cal"], o["accuracy_mean"] * 100,
            yerr=o["accuracy_std"].fillna(0) * 100,
            marker="o", capsize=3, label=method, linewidth=2,
        )
    ax.axhline(25, color="gray", linestyle=":", label="chance")
    ax.axhline(53.9, color="black", linestyle="--", alpha=0.6, label="v2 best 53.9%")
    ax.set_xlabel("Calibration trials n")
    ax.set_ylabel("Mean test accuracy (%)")
    ax.set_title("Few-shot calibration v3")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fewshot_v3_curves.png", dpi=150)
    plt.close()

    # highlight subjects
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, tgt in zip(axes, ["A03", "A08", "A04"]):
        sub = summary[summary["target"] == tgt]
        for method in methods:
            tdf = sub[sub["method"] == method].sort_values("n_cal")
            if tdf.empty:
                continue
            ax.plot(tdf["n_cal"], tdf["accuracy_mean"] * 100, "o-", label=method)
        ax.set_title(tgt)
        ax.set_xlabel("n")
        ax.set_ylabel("Acc %")
        ax.set_ylim(0, 100)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fewshot_v3_selected_subjects.png", dpi=150)
    plt.close()

    lines = ["Few-shot Calibration v3 Report", "=" * 50, ""]
    best_n40 = 0.0
    best_m = ""
    for method in methods:
        lines.append(f"[{method}]")
        for _, r in overall[overall["method"] == method].sort_values("n_cal").iterrows():
            lines.append(
                f"  n={int(r['n_cal']):2d}: {r['accuracy_mean']:.1%} ± {r['accuracy_std']:.1%}"
            )
            if int(r["n_cal"]) == 40 and r["accuracy_mean"] > best_n40:
                best_n40 = float(r["accuracy_mean"])
                best_m = method
        lines.append("")
    lines.append(f"Best @ n=40: {best_m} = {best_n40:.1%}")
    report = "\n".join(lines)
    (OUT_DIR / "fewshot_v3_report.txt").write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"Saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
