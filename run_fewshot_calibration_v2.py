"""
少样本校准曲线 v2：域对齐 + 目标加权（提升版）

相对 v1 朴素拼接（~38.6%→44.1%），本脚本增加：
  1. Euclidean Alignment（按受试者协方差白化）
  2. 目标校准试次高权重（SVM sample_weight）
  3. CSP 仅在源域拟合、分类器在源+目标上适配（可选）

用法:
    python run_fewshot_calibration_v2.py
    python run_fewshot_calibration_v2.py --seeds 3 --methods ea_weighted,ea_csp_adapt
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mne.decoding import CSP
from sklearn.metrics import accuracy_score, cohen_kappa_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import GDF_CSP_COMPONENTS, GDF_DIR, OUTPUTS_DIR, RANDOM_STATE
from src.euclidean_alignment import align_by_groups, apply_alignment, mean_covariance
from src.gdf_loader import subject_to_gdf_path
from src.gdf_preprocessing import load_mi_epochs_flexible

OUT_DIR = OUTPUTS_DIR / "experiments" / "fewshot_calibration_v2"

UNIFIED = {"bandpass": (8.0, 30.0), "tmin": 0.5, "tmax": 2.5, "car": False}
ALL_SUBJECTS = [f"A{i:02d}" for i in range(1, 10)]
TEST_RATIO = 0.5
TARGET_WEIGHT = 15.0  # 目标校准试次相对权重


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
    if n > len(y_cal):
        raise ValueError(f"n={n} > cal pool {len(y_cal)}")
    sss = StratifiedShuffleSplit(n_splits=1, train_size=n, random_state=seed)
    idx, _ = next(sss.split(X_cal, y_cal))
    return X_cal[idx], y_cal[idx]


def build_svm() -> SVC:
    return SVC(kernel="rbf", random_state=RANDOM_STATE, class_weight="balanced")


def method_naive(X_src, y_src, X_ft, y_ft, X_test, y_test):
    """v1 基线：直接拼接。"""
    if len(y_ft):
        X_tr = np.concatenate([X_src, X_ft])
        y_tr = np.concatenate([y_src, y_ft])
    else:
        X_tr, y_tr = X_src, y_src
    pipe = Pipeline([
        ("csp", CSP(n_components=GDF_CSP_COMPONENTS, reg="ledoit_wolf", log=True)),
        ("scaler", StandardScaler()),
        ("svm", build_svm()),
    ])
    pipe.fit(X_tr, y_tr)
    return pipe.predict(X_test)


def _ea_prepare(
    data_src: Dict[str, Tuple[np.ndarray, np.ndarray]],
    sources: List[str],
    X_ft: np.ndarray,
    y_ft: np.ndarray,
    X_test: np.ndarray,
    target: str,
):
    """源域按人 EA；目标用校准池估 R（n=0 时用测试集无标签协方差做无监督对齐）。"""
    X_list, y_list, g_list = [], [], []
    refs = {}
    for s in sources:
        Xs, ys = data_src[s]
        refs[s] = mean_covariance(Xs)
        X_list.append(apply_alignment(Xs, refs[s]))
        y_list.append(ys)
        g_list.append(np.array([s] * len(ys)))

    X_src_ea = np.concatenate(X_list)
    y_src_ea = np.concatenate(y_list)

    if len(y_ft) > 0:
        refs[target] = mean_covariance(X_ft)
    else:
        # 零标签校准：仅用测试试次协方差做无监督 EA（不用标签）
        refs[target] = mean_covariance(X_test)

    X_ft_ea = apply_alignment(X_ft, refs[target]) if len(y_ft) else X_ft
    X_test_ea = apply_alignment(X_test, refs[target])
    return X_src_ea, y_src_ea, X_ft_ea, X_test_ea


def method_ea_joint(X_src_ea, y_src_ea, X_ft_ea, y_ft, X_test_ea, weighted: bool):
    if len(y_ft):
        X_tr = np.concatenate([X_src_ea, X_ft_ea])
        y_tr = np.concatenate([y_src_ea, y_ft])
        if weighted:
            w = np.concatenate([
                np.ones(len(y_src_ea)),
                np.full(len(y_ft), TARGET_WEIGHT),
            ])
        else:
            w = None
    else:
        X_tr, y_tr, w = X_src_ea, y_src_ea, None

    csp = CSP(n_components=GDF_CSP_COMPONENTS, reg="ledoit_wolf", log=True)
    feats = csp.fit_transform(X_tr, y_tr)
    scaler = StandardScaler()
    feats = scaler.fit_transform(feats)
    svm = build_svm()
    if w is None:
        svm.fit(feats, y_tr)
    else:
        svm.fit(feats, y_tr, sample_weight=w)

    ft = scaler.transform(csp.transform(X_test_ea))
    return svm.predict(ft)


def method_ea_csp_adapt(X_src_ea, y_src_ea, X_ft_ea, y_ft, X_test_ea):
    """CSP 只在源域 fit；SVM 在源+目标上加权适配。"""
    csp = CSP(n_components=GDF_CSP_COMPONENTS, reg="ledoit_wolf", log=True)
    csp.fit(X_src_ea, y_src_ea)

    if len(y_ft):
        X_tr = np.concatenate([X_src_ea, X_ft_ea])
        y_tr = np.concatenate([y_src_ea, y_ft])
        w = np.concatenate([
            np.ones(len(y_src_ea)),
            np.full(len(y_ft), TARGET_WEIGHT),
        ])
    else:
        X_tr, y_tr = X_src_ea, y_src_ea
        w = None

    feats = csp.transform(X_tr)
    scaler = StandardScaler()
    feats = scaler.fit_transform(feats)
    svm = build_svm()
    if w is None:
        svm.fit(feats, y_tr)
    else:
        svm.fit(feats, y_tr, sample_weight=w)

    return svm.predict(scaler.transform(csp.transform(X_test_ea)))


def run_one(method, data, sources, target, X_ft, y_ft, X_test, y_test):
    X_src = np.concatenate([data[s][0] for s in sources])
    y_src = np.concatenate([data[s][1] for s in sources])

    if method == "naive":
        pred = method_naive(X_src, y_src, X_ft, y_ft, X_test, y_test)
    else:
        src_dict = {s: data[s] for s in sources}
        X_src_ea, y_src_ea, X_ft_ea, X_test_ea = _ea_prepare(
            src_dict, sources, X_ft, y_ft, X_test, target
        )
        if method == "ea_joint":
            pred = method_ea_joint(X_src_ea, y_src_ea, X_ft_ea, y_ft, X_test_ea, False)
        elif method == "ea_weighted":
            pred = method_ea_joint(X_src_ea, y_src_ea, X_ft_ea, y_ft, X_test_ea, True)
        elif method == "ea_csp_adapt":
            pred = method_ea_csp_adapt(X_src_ea, y_src_ea, X_ft_ea, y_ft, X_test_ea)
        else:
            raise ValueError(method)

    return {
        "accuracy": float(accuracy_score(y_test, pred)),
        "kappa": float(cohen_kappa_score(y_test, pred)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subjects", default="all")
    parser.add_argument("--n_list", default="0,5,10,20,40")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument(
        "--methods",
        default="naive,ea_weighted,ea_csp_adapt",
        help="naive,ea_joint,ea_weighted,ea_csp_adapt",
    )
    args = parser.parse_args()

    subjects = ALL_SUBJECTS if args.subjects == "all" else [
        s.strip().upper() for s in args.subjects.split(",")
    ]
    n_list = [int(x) for x in args.n_list.split(",")]
    methods = [m.strip() for m in args.methods.split(",")]
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  Few-shot Calibration v2 (EA + weighted)")
    print(f"  methods={methods}  n={n_list}  seeds={args.seeds}")
    print("=" * 60)

    data = {}
    for s in ALL_SUBJECTS:
        data[s] = load_subject(s)
        print(f"  loaded {s}: {len(data[s][1])} trials")

    rows = []
    raw_path = OUT_DIR / "fewshot_v2_raw.csv"
    done = set()
    if raw_path.exists():
        prev = pd.read_csv(raw_path)
        rows = prev.to_dict("records")
        done = {
            (r["target"], r["method"], int(r["n_cal"]), int(r["seed"]))
            for r in rows
        }
        print(f"Resume: {len(done)} runs already done")

    for target in subjects:
        sources = [s for s in ALL_SUBJECTS if s != target]
        print(f"\n----- Target {target} -----")
        for seed_i in range(args.seeds):
            seed = RANDOM_STATE + seed_i * 17
            X_cal, y_cal, X_test, y_test = split_cal_test(data[target][0], data[target][1], seed)
            for n in n_list:
                if n > len(y_cal):
                    continue
                X_ft, y_ft = sample_n_shots(X_cal, y_cal, n, seed)
                for method in methods:
                    key = (target, method, n, seed)
                    if key in done:
                        continue
                    t0 = time.time()
                    m = run_one(method, data, sources, target, X_ft, y_ft, X_test, y_test)
                    elapsed = round(time.time() - t0, 1)
                    rows.append({
                        "target": target,
                        "method": method,
                        "n_cal": n,
                        "seed": seed,
                        "accuracy": m["accuracy"],
                        "kappa": m["kappa"],
                        "elapsed_sec": elapsed,
                    })
                    done.add(key)
                    print(
                        f"  {target} | {method:14s} | n={n:2d} | "
                        f"acc={m['accuracy']:.1%} | {elapsed}s",
                        flush=True,
                    )
        # checkpoint after each target
        pd.DataFrame(rows).to_csv(raw_path, index=False)
        print(f"  checkpoint saved ({len(rows)} rows)", flush=True)

    raw = pd.DataFrame(rows)
    raw.to_csv(OUT_DIR / "fewshot_v2_raw.csv", index=False)

    summary = (
        raw.groupby(["target", "method", "n_cal"], as_index=False)
        .agg(
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            kappa_mean=("kappa", "mean"),
        )
    )
    summary.to_csv(OUT_DIR / "fewshot_v2_summary.csv", index=False)

    overall = (
        summary.groupby(["method", "n_cal"], as_index=False)
        .agg(
            accuracy_mean=("accuracy_mean", "mean"),
            accuracy_std=("accuracy_mean", "std"),
        )
    )
    overall.to_csv(OUT_DIR / "fewshot_v2_overall.csv", index=False)

    # plot: methods as panels, or one figure with method curves (mean)
    fig, ax = plt.subplots(figsize=(8, 5))
    for method in methods:
        o = overall[overall["method"] == method].sort_values("n_cal")
        ax.errorbar(
            o["n_cal"], o["accuracy_mean"] * 100,
            yerr=o["accuracy_std"].fillna(0) * 100,
            marker="o", capsize=3, label=method, linewidth=2,
        )
    ax.axhline(25, color="gray", linestyle=":", label="chance")
    ax.set_xlabel("Calibration trials n")
    ax.set_ylabel("Mean test accuracy (%)")
    ax.set_title("Few-shot calibration v2: EA + target weighting")
    ax.set_ylim(0, 100)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fewshot_v2_curves.png", dpi=150)
    plt.close()

    # per-subject best method curve for A09 / hard subjects
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, tgt in zip(axes, ["A09", "A04", "A06"]):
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
    plt.savefig(OUT_DIR / "fewshot_v2_selected_subjects.png", dpi=150)
    plt.close()

    lines = [
        "Few-shot Calibration v2 Report",
        "=" * 50,
        "Methods: naive | ea_joint | ea_weighted | ea_csp_adapt",
        "",
        "Overall mean:",
    ]
    for method in methods:
        lines.append(f"\n[{method}]")
        for _, r in overall[overall["method"] == method].sort_values("n_cal").iterrows():
            lines.append(
                f"  n={int(r['n_cal']):2d}: {r['accuracy_mean']:.1%} ± {r['accuracy_std']:.1%}"
            )
    report = "\n".join(lines)
    (OUT_DIR / "fewshot_v2_report.txt").write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"\nSaved to {OUT_DIR}")


if __name__ == "__main__":
    main()
