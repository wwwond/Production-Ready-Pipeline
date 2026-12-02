import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np


CACHE_PATH = Path("results/metrics/_scores_cache.json")
OUT_PATH = Path("results/metrics/_calibration_split.json")


def one_split(normal: np.ndarray, anomaly: np.ndarray, holdout: np.ndarray,
              p: float, rng: np.random.Generator) -> dict:
    """test/good을 calib/eval로 나누고 두 방식의 임계값을 eval에서 비교."""
    n = len(normal)
    idx = rng.permutation(n)
    n_calib = n // 2

    calib = normal[idx[:n_calib]]
    ev    = normal[idx[n_calib:]]

    thr_train = float(np.percentile(holdout, p))   # 현재 
    thr_calib = float(np.percentile(calib,   p))   # 재보정

    return {
        "thr_train"    : thr_train,
        "thr_calib"    : thr_calib,
        "fpr_train"    : float((ev      >= thr_train).mean()),
        "fpr_calib"    : float((ev      >= thr_calib).mean()),
        "recall_train" : float((anomaly >= thr_train).mean()),
        "recall_calib" : float((anomaly >= thr_calib).mean()),
        "n_calib"      : n_calib,
        "n_eval"       : n - n_calib,
    }


def run_category(d: dict, p: float, n_splits: int, seed: int = 0) -> dict:
    holdout = np.array(d["holdout"])
    normal  = np.array(d["normal"])
    anomaly = np.array(d["anomaly"])

    rng  = np.random.default_rng(seed)
    runs = [one_split(normal, anomaly, holdout, p, rng) for _ in range(n_splits)]

    agg = {k: float(np.mean([r[k] for r in runs]))
           for k in ("thr_train", "thr_calib", "fpr_train", "fpr_calib",
                     "recall_train", "recall_calib")}
    agg["fpr_calib_std"] = float(np.std([r["fpr_calib"] for r in runs]))
    agg["fpr_train_std"] = float(np.std([r["fpr_train"] for r in runs]))
    agg["n_calib"]  = runs[0]["n_calib"]
    agg["n_eval"]   = runs[0]["n_eval"]
    agg["n_holdout"] = len(holdout)
    agg["fpr_resolution"] = 1.0 / runs[0]["n_eval"]   # 측정 가능한 최소 FPR 간격
    return agg


def print_report(results: dict, p: float, n_splits: int) -> None:
    target = (100.0 - p) / 100.0

    print(f"\n{'=' * 78}")
    print(f"임계값 재보정 실험 | p{p} | 분할 {n_splits}회 평균 | 목표 FPR {target:.3f}")
    print(f"{'=' * 78}")
    print(f"{'category':<13}{'n_cal':>6}{'n_ev':>6}{'해상도':>8}"
          f"{'FPR(train)':>12}{'FPR(calib)':>12}{'R(train)':>10}{'R(calib)':>10}")
    print("-" * 78)

    for cat, a in results.items():
        print(f"{cat:<13}{a['n_calib']:>6}{a['n_eval']:>6}"
              f"{a['fpr_resolution']:>8.3f}"
              f"{a['fpr_train']:>12.3f}{a['fpr_calib']:>12.3f}"
              f"{a['recall_train']:>10.3f}{a['recall_calib']:>10.3f}")

    print("-" * 78)
    mean = lambda k: np.mean([a[k] for a in results.values()])
    print(f"{'MEAN':<13}{'':>20}"
          f"{mean('fpr_train'):>12.3f}{mean('fpr_calib'):>12.3f}"
          f"{mean('recall_train'):>10.3f}{mean('recall_calib'):>10.3f}")

    # 해석 
    ft, fc = mean("fpr_train"), mean("fpr_calib")
    print(f"\n목표 FPR {target:.3f} 대비")
    print(f"  현재 방식(train holdout): {ft:.3f}  ({ft / target:.1f}배)")
    print(f"  재보정(운영 데이터)     : {fc:.3f}  ({fc / target:.1f}배)")

    # 측정 해상도 한계 경고
    res = np.mean([a["fpr_resolution"] for a in results.values()])
    print(f"\n주의: eval 절반 평균 {np.mean([a['n_eval'] for a in results.values()]):.0f}장 "
          f"-> FPR 측정 해상도 평균 {res:.3f}")
    if target < res:
        print(f"      목표 FPR({target:.3f})이 해상도보다 작아, 단일 분할로는 "
              f"목표 달성 여부를 판정할 수 없다. 분할 평균으로만 비교할 것.")

    # 카테고리별 개선 폭
    print(f"\n재보정으로 FPR이 가장 많이 줄어든 카테고리")
    deltas = sorted(((a["fpr_train"] - a["fpr_calib"], cat)
                     for cat, a in results.items()), reverse=True)
    for dv, cat in deltas[:5]:
        print(f"  {cat:<13}{dv:+.3f}")
    print(f"재보정이 오히려 나빠진 카테고리")
    worse = [(dv, cat) for dv, cat in deltas if dv < 0]
    if worse:
        for dv, cat in worse:
            print(f"  {cat:<13}{dv:+.3f}")
    else:
        print("  없음")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--percentile", type=float, default=99.0)
    parser.add_argument("--n-splits", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if not CACHE_PATH.exists():
        raise SystemExit(f"점수 캐시가 없습니다: {CACHE_PATH}\n"
                         "먼저 실행: python threshold_sweep.py")

    cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))

    results = {cat: run_category(d, args.percentile, args.n_splits, args.seed)
               for cat, d in cache.items()}

    print_report(results, args.percentile, args.n_splits)

    OUT_PATH.write_text(json.dumps(
        {"percentile": args.percentile, "n_splits": args.n_splits,
         "seed": args.seed, "results": results},
        indent=2), encoding="utf-8")
    print(f"\n저장: {OUT_PATH}")