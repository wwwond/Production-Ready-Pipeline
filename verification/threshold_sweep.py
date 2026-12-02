import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import yaml
from loguru import logger

from models.patchcore.inference import AnomalyDetector


MVTEC_CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather",
    "metal_nut", "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper",
]

PERCENTILES = [90.0, 95.0, 97.5, 99.0, 99.5, 100.0]

CACHE_PATH = Path("results/metrics/_scores_cache.json")


# 점수 (한 번만 수행하고 저장용)
def collect_scores(base_config: dict, categories: list) -> dict:
    cache = {}

    for cat in categories:
        cfg = json.loads(json.dumps(base_config))
        cfg["data"]["category"] = cat

        try:
            detector = AnomalyDetector(cfg)
        except FileNotFoundError as e:
            logger.error(f"[{cat}] 건너뜀: {e}")
            continue

        root = Path(cfg["data"]["root"]) / cat

        logger.info(f"[{cat}] holdout 추론 중")
        holdout = [detector.raw_score(p) for p in detector.holdout_paths()]

        logger.info(f"[{cat}] 테스트 추론 중")
        normal, anomaly = [], []
        for p in sorted((root / "test").rglob("*.png")):
            s = detector.raw_score(str(p))
            (normal if p.parent.name == "good" else anomaly).append(s)

        cache[cat] = {"holdout": holdout, "normal": normal, "anomaly": anomaly}
        logger.info(f"[{cat}] holdout {len(holdout)} / 정상 {len(normal)} / 이상 {len(anomaly)}")

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    logger.info(f"점수 캐시 저장: {CACHE_PATH}")
    return cache


# 백분위수 민감도
def interp_position(p: float, n: int) -> float:
    return (p / 100.0) * (n - 1)


def sweep(cache: dict) -> dict:
    results = {}

    for cat, d in cache.items():
        hold    = np.array(d["holdout"])
        normal  = np.array(d["normal"])
        anomaly = np.array(d["anomaly"])

        rows = []
        for p in PERCENTILES:
            thr = float(np.percentile(hold, p))
            rows.append({
                "percentile"   : p,
                "threshold"    : thr,
                "target_fpr"   : (100.0 - p) / 100.0,   # 학습 분포 기준 기대 오탐율
                "actual_fpr"   : float((normal  >= thr).mean()),
                "recall"       : float((anomaly >= thr).mean()),
                "rank_position": interp_position(p, len(hold)),
                "n_holdout"    : len(hold),
            })
        results[cat] = rows

    return results


def print_report(results: dict) -> None:
    # 1) 카테고리별 상세
    for cat, rows in results.items():
        n = rows[0]["n_holdout"]
        print(f"\n[{cat}]  holdout {n}장")
        print(f"{'p':>7}{'위치':>9}{'threshold':>12}{'목표FPR':>10}"
              f"{'실제FPR':>10}{'recall':>9}")
        print("-" * 57)
        for r in rows:
            print(f"{r['percentile']:>7.1f}{r['rank_position']:>9.2f}"
                  f"{r['threshold']:>12.4f}{r['target_fpr']:>10.3f}"
                  f"{r['actual_fpr']:>10.3f}{r['recall']:>9.3f}")

    # 2) 백분위수별 전체 평균
    print(f"\n\n{'=' * 57}")
    print("백분위수별 15개 카테고리 평균")
    print(f"{'=' * 57}")
    print(f"{'p':>7}{'목표FPR':>10}{'평균 실제FPR':>14}{'평균 recall':>13}{'FPR 최대':>10}")
    print("-" * 57)

    for i, p in enumerate(PERCENTILES):
        fprs    = [rows[i]["actual_fpr"] for rows in results.values()]
        recalls = [rows[i]["recall"]     for rows in results.values()]
        print(f"{p:>7.1f}{(100 - p) / 100:>10.3f}{np.mean(fprs):>14.3f}"
              f"{np.mean(recalls):>13.3f}{max(fprs):>10.3f}")

    # 3) p99 기준 전이 실패 크기 추론 code
    i99 = PERCENTILES.index(99.0)
    fprs99 = {cat: rows[i99]["actual_fpr"] for cat, rows in results.items()}
    print(f"\n학습 분포 기준 목표 오탐율 1.0% (p99) 대비,")
    print(f"  테스트 분포 실제 오탐율 평균 {np.mean(list(fprs99.values())) * 100:.1f}%"
          f" (최대 {max(fprs99.values()) * 100:.1f}%, {max(fprs99, key=fprs99.get)})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--category", default=None, help="한 카테고리만")
    parser.add_argument("--recompute", action="store_true", help="캐시 무시하고 재추론")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        base_config = yaml.safe_load(f)

    categories = [args.category] if args.category else MVTEC_CATEGORIES

    if CACHE_PATH.exists() and not args.recompute:
        cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        missing = [c for c in categories if c not in cache]
        if missing:
            logger.info(f"캐시에 없는 카테고리 추론: {missing}")
            cache.update(collect_scores(base_config, missing))
        cache = {c: cache[c] for c in categories if c in cache}
        logger.info(f"캐시 사용: {CACHE_PATH}")
    else:
        cache = collect_scores(base_config, categories)

    results = sweep(cache)
    print_report(results)

    out = Path("results/metrics/_threshold_sweep.json")
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n저장: {out}")
