"""
少样本校准曲线（Few-shot Calibration Curve）

科学问题:
  零校准跨人准确率约 39%。若目标受试者仅提供 n=0/5/10/20/40 个试次做校准，
  测试准确率如何随 n 变化？

协议:
  - 对每个目标受试者 T:
      Source = 其余 8 人全部 trial
      Target 分层: 校准池 / 固定测试集（测试集不随 n 改变）
  - n=0: Source 训练 → 测固定测试集（零校准 / LOSO）
  - n>0: Source + n 个目标校准试次 联合训练 → 测同一测试集
  - 方法: CSP+SVM（与主项目一致）; 可选 Riemannian
  - 每个 (target, n) 重复 multiple seeds，报告 mean±std

用法:
    python run_fewshot_calibration.py
    python run_fewshot_calibration.py --subjects A01,A03,A04,A06
    python run_fewshot_calibration.py --n_list 0,5,10,20,40 --seeds 5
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import GDF_CSP_COMPONENTS, GDF_DIR, OUTPUTS_DIR, RANDOM_STATE
from src.gdf_loader import subject_to_gdf_path
from src.gdf_preprocessing import load_mi_epochs_flexible

OUT_DIR = OUTPUTS_DIR / "experiments" / "fewshot_calibration"

UNIFIED = {
    "bandpass": (8.0, 30.0),
    "tmin": 0.5,
    "tmax": 2.5,
    "car": False,
}

ALL_SUBJECTS = [f"A{i:02d}" for i in range(1, 10)]
DEFAULT_N_LIST = [0, 5, 10, 20, 40]
DEFAULT_SEEDS = 5
TEST_RATIO = 0.5  # 固定测试集占目标受试者的 50%，保证 n=40 时校准池仍够用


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


def build_csp_svm() -> Pipeline:
    return Pipeline([
        ("csp", CSP(n_components=GDF_CSP_COMPONENTS, reg="ledoit_wolf", log=True)),
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="rbf", random_state=RANDOM_STATE)),
    ])


def build_riemannian() -> Pipeline:
    from pyriemann.estimation import Covariances
    from pyriemann.tangentspace import TangentSpace

    return Pipeline([
        ("cov", Covariances(estimator="lwf")),
        ("ts", TangentSpace()),
        ("lr", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
    ])


def build_estimator(method: str) -> Pipeline:
    if method == "riemannian":
        return build_riemannian()
    return build_csp_svm()


def split_cal_test(
    X: np.ndarray,
    y: np.ndarray,
    seed: int,
    test_ratio: float = TEST_RATIO,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """固定测试集；校准池 = 剩余。"""
    sss = StratifiedShuffleSplit(n_splits=1, test_size=test_ratio, random_state=seed)
    cal_idx, test_idx = next(sss.split(X, y))
    return X[cal_idx], y[cal_idx], X[test_idx], y[test_idx]


def sample_n_shots(
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    n: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """从校准池分层抽取 n 个试次；n=0 返回空。"""
    if n <= 0:
        return np.empty((0, *X_cal.shape[1:])), np.empty(0, dtype=int)
    if n > len(y_cal):
        raise ValueError(f"n={n} > calibration pool size {len(y_cal)}")
    sss = StratifiedShuffleSplit(n_splits=1, train_size=n, random_state=seed)
    idx, _ = next(sss.split(X_cal, y_cal))
    return X_cal[idx], y_cal[idx]


def run_one(
    X_src: np.ndarray,
    y_src: np.ndarray,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    n: int,
    method: str,
    seed: int,
) -> Dict[str, float]:
    X_ft, y_ft = sample_n_shots(X_cal, y_cal, n, seed)
    if n == 0:
        X_train, y_train = X_src, y_src
    else:
        X_train = np.concatenate([X_src, X_ft], axis=0)
        y_train = np.concatenate([y_src, y_ft], axis=0)

    pipe = build_estimator(method)
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    return {
        "accuracy": float(accuracy_score(y_test, pred)),
        "kappa": float(cohen_kappa_score(y_test, pred)),
        "n_cal_used": int(len(y_ft)),
        "n_test": int(len(y_test)),
        "n_source": int(len(y_src)),
    }


def run_for_target(
    target: str,
    data: Dict[str, Tuple[np.ndarray, np.ndarray]],
    n_list: List[int],
    methods: List[str],
    n_seeds: int,
) -> List[Dict]:
    sources = [s for s in ALL_SUBJECTS if s != target]
    X_src = np.concatenate([data[s][0] for s in sources], axis=0)
    y_src = np.concatenate([data[s][1] for s in sources], axis=0)
    X_tgt, y_tgt = data[target]

    rows = []
    for method in methods:
        for seed_i in range(n_seeds):
            seed = RANDOM_STATE + seed_i * 17
            X_cal, y_cal, X_test, y_test = split_cal_test(X_tgt, y_tgt, seed)
            for n in n_list:
                if n > 0 and n > len(y_cal):
                    print(f"  skip {target} n={n}: cal pool={len(y_cal)}")
                    continue
                t0 = time.time()
                m = run_one(X_src, y_src, X_cal, y_cal, X_test, y_test, n, method, seed)
                elapsed = round(time.time() - t0, 1)
                row = {
                    "target": target,
                    "method": method,
                    "n_cal": n,
                    "seed": seed,
                    "accuracy": m["accuracy"],
                    "kappa": m["kappa"],
                    "n_test": m["n_test"],
                    "n_source": m["n_source"],
                    "elapsed_sec": elapsed,
                }
                rows.append(row)
                print(
                    f"  {target} | {method} | n={n:2d} | seed={seed} | "
                    f"acc={m['accuracy']:.1%} | kappa={m['kappa']:.3f} | {elapsed}s"
                )
    return rows


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    g = (
        df.groupby(["target", "method", "n_cal"], as_index=False)
        .agg(
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            kappa_mean=("kappa", "mean"),
            kappa_std=("kappa", "std"),
            n_runs=("accuracy", "count"),
        )
    )
    return g


def plot_curves(summary: pd.DataFrame, out_path: Path) -> None:
    methods = sorted(summary["method"].unique())
    fig, axes = plt.subplots(1, len(methods), figsize=(6 * len(methods), 5), squeeze=False)
    for ax, method in zip(axes[0], methods):
        sub = summary[summary["method"] == method]
        for target in sorted(sub["target"].unique()):
            tdf = sub[sub["target"] == target].sort_values("n_cal")
            ax.errorbar(
                tdf["n_cal"],
                tdf["accuracy_mean"] * 100,
                yerr=tdf["accuracy_std"].fillna(0) * 100,
                marker="o",
                label=target,
                capsize=3,
            )
        # overall mean
        overall = (
            sub.groupby("n_cal", as_index=False)
            .agg(m=("accuracy_mean", "mean"), s=("accuracy_std", "mean"))
        )
        ax.plot(
            overall["n_cal"],
            overall["m"] * 100,
            "k--",
            linewidth=2,
            label="mean",
        )
        ax.axhline(25, color="gray", linestyle=":", linewidth=1, label="chance")
        ax.set_xlabel("Calibration trials (n)")
        ax.set_ylabel("Test accuracy (%)")
        ax.set_title(f"Few-shot calibration — {method}")
        ax.set_ylim(0, 100)
        ax.legend(fontsize=7, ncol=2, loc="lower right")
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def write_report(summary: pd.DataFrame, overall: pd.DataFrame, path: Path) -> None:
    lines = [
        "少样本校准曲线实验报告",
        "=" * 50,
        "",
        "科学问题:",
        "  零校准跨人准确率约 39%。目标受试者提供 n 个校准试次后，",
        "  测试准确率如何随 n 变化？",
        "",
        "协议:",
        "  Source = 其余 8 人全部 trial",
        "  Target 分层: 50% 校准池 / 50% 固定测试集",
        "  n=0: 仅 Source 训练（LOSO）",
        "  n>0: Source + n 个目标校准试次联合训练",
        "",
        "总体均值（跨受试者平均）:",
    ]
    for method in sorted(overall["method"].unique()):
        lines.append(f"\n  [{method}]")
        mdf = overall[overall["method"] == method].sort_values("n_cal")
        for _, r in mdf.iterrows():
            lines.append(
                f"    n={int(r['n_cal']):2d}: "
                f"{r['accuracy_mean']:.1%} ± {r['accuracy_std']:.1%}"
            )
    lines.extend(["", "各受试者明细见 fewshot_calibration_summary.csv", ""])
    # highlight hard subjects
    hard = summary[summary["target"].isin(["A04", "A06"])]
    if not hard.empty:
        lines.append("难被试 A04/A06（文献对照: 已知难被试，非本 pipeline 独有）:")
        for target in ["A04", "A06"]:
            tdf = hard[hard["target"] == target]
            for method in sorted(tdf["method"].unique()):
                lines.append(f"  {target} [{method}]:")
                for _, r in tdf[tdf["method"] == method].sort_values("n_cal").iterrows():
                    lines.append(
                        f"    n={int(r['n_cal']):2d}: {r['accuracy_mean']:.1%}"
                    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="少样本校准曲线")
    parser.add_argument("--subjects", type=str, default="all")
    parser.add_argument("--n_list", type=str, default="0,5,10,20,40")
    parser.add_argument("--seeds", type=int, default=DEFAULT_SEEDS)
    parser.add_argument(
        "--methods",
        type=str,
        default="csp_svm",
        help="csp_svm 或 csp_svm,riemannian",
    )
    args = parser.parse_args()

    if not GDF_DIR.exists() or not list(GDF_DIR.glob("A*T.gdf")):
        raise FileNotFoundError(
            f"未找到 GDF: {GDF_DIR}\n"
            "请下载 https://www.bbci.de/competition/download/competition_iv/BCICIV_2a_gdf.zip"
        )

    if args.subjects == "all":
        subjects = ALL_SUBJECTS
    else:
        subjects = [s.strip().upper() for s in args.subjects.split(",")]

    n_list = [int(x) for x in args.n_list.split(",")]
    methods = [m.strip() for m in args.methods.split(",")]

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  少样本校准曲线 (Few-shot Calibration)")
    print(f"  targets={subjects}")
    print(f"  n_list={n_list}  seeds={args.seeds}  methods={methods}")
    print("=" * 60)

    print("\n加载全部受试者数据...")
    data = {}
    for s in ALL_SUBJECTS:
        X, y = load_subject(s)
        data[s] = (X, y)
        print(f"  {s}: trials={len(y)}")

    all_rows: List[Dict] = []
    for target in subjects:
        print(f"\n----- Target {target} -----")
        all_rows.extend(
            run_for_target(target, data, n_list, methods, args.seeds)
        )

    raw = pd.DataFrame(all_rows)
    raw.to_csv(OUT_DIR / "fewshot_calibration_raw.csv", index=False)

    summary = summarize(raw)
    summary.to_csv(OUT_DIR / "fewshot_calibration_summary.csv", index=False)

    overall = (
        summary.groupby(["method", "n_cal"], as_index=False)
        .agg(
            accuracy_mean=("accuracy_mean", "mean"),
            accuracy_std=("accuracy_mean", "std"),
        )
    )
    overall.to_csv(OUT_DIR / "fewshot_calibration_overall.csv", index=False)

    plot_curves(summary, OUT_DIR / "fewshot_calibration_curves.png")
    write_report(summary, overall, OUT_DIR / "fewshot_calibration_report.txt")

    print("\n" + "=" * 60)
    print("总体均值:")
    for _, r in overall.sort_values(["method", "n_cal"]).iterrows():
        print(
            f"  [{r['method']}] n={int(r['n_cal']):2d}: "
            f"{r['accuracy_mean']:.1%} ± {r['accuracy_std']:.1%}"
        )
    print(f"\n结果目录: {OUT_DIR}")


if __name__ == "__main__":
    main()
