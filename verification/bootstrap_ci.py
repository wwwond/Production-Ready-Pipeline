import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np


CACHE_PATH = Path("results/metrics/_scores_cache.json")
OUT_PATH = Path("results/metrics/_bootstrap_ci.json")

PAPER_MEAN = 0.990   # 논문 평균 이미지 AUROC


def auroc(normal: np.ndarray, anomaly: np.ndarray) -> float:
    n_neg, n_pos = len(normal), len(anomaly)
    allv = np.concatenate([normal, anomaly])

    # 평균 순위
    order = allv.argsort()
    ranks = np.empty(len(allv), dtype=float)
    ranks[order] = np.arange(1, len(allv) + 1)

    # 동점이 생기면 보정하는 일
    uniq, inv, counts = np.unique(allv, return_inverse=True, return_counts=True)
    if (counts > 1).any():
        sums = np.zeros(len(uniq))
        np.add.at(sums, inv, ranks)
        ranks = (sums / counts)[inv]

    r_pos = ranks[n_neg:].sum()
    u = r_pos - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_neg * n_pos))


def bootstrap_auroc(normal: np.ndarray, anomaly: np.ndarray,
                    n_boot: int, rng: np.random.Generator) -> np.ndarray:
    n_neg, n_pos = len(normal), len(anomaly)
    out = np.empty(n_boot)

    for b in range(n_boot):
        bn = normal[rng.integers(0, n_neg, n_neg)]
        ba = anomaly[rng.integers(0, n_pos, n_pos)]
        out[b] = auroc(bn, ba)

    return out


def run(cache: dict, n_boot: int, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    results = {}
    boots_all = []

    for cat, d in cache.items():
        normal  = np.array(d["normal"])
        anomaly = np.array(d["anomaly"])

        point = auroc(normal, anomaly)
        boots = bootstrap_auroc(normal, anomaly, n_boot, rng)
        lo, hi = np.percentile(boots, [2.5, 97.5])

        results[cat] = {
            "auroc"     : point,
            "ci_low"    : float(lo),
            "ci_high"   : float(hi),
            "ci_width"  : float(hi - lo),
            "std"       : float(boots.std()),
            "n_normal"  : len(normal),
            "n_anomaly" : len(anomaly),
            "n_pairs"   : len(normal) * len(anomaly),
            #해상도
            "resolution": 1.0 / (len(normal) * len(anomaly)),
        }
        boots_all.append(boots)

    # 15개 평균에도 구간을 붙인다.
    # 각 부트스트랩 반복에서 카테고리별 AUROC를 평균해 '평균의 분포'를 만든다.
    mean_boots = np.mean(np.stack(boots_all, axis=0), axis=0)
    lo, hi = np.percentile(mean_boots, [2.5, 97.5])

    results["__mean__"] = {
        "auroc"   : float(np.mean([r["auroc"] for k, r in results.items()
                                   if k != "__mean__"])),
        "ci_low"  : float(lo),
        "ci_high" : float(hi),
        "ci_width": float(hi - lo),
        "std"     : float(mean_boots.std()),
    }
    return results


def print_report(results: dict, n_boot: int) -> None:
    m = results["__mean__"]
    cats = {k: v for k, v in results.items() if k != "__mean__"}

    print(f"\n{'=' * 74}")
    print(f"image AUROC 95% 신뢰구간 | 이미지 단위 부트스트랩 B={n_boot}")
    print(f"{'=' * 74}")
    print(f"{'category':<13}{'n_neg':>6}{'n_pos':>6}{'쌍':>8}"
          f"{'AUROC':>9}{'95% CI':>20}{'폭':>8}")
    print("-" * 74)

    for cat, r in sorted(cats.items(), key=lambda x: -x[1]["ci_width"]):
        ci = f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}]"
        print(f"{cat:<13}{r['n_normal']:>6}{r['n_anomaly']:>6}{r['n_pairs']:>8}"
              f"{r['auroc']:>9.4f}{ci:>20}{r['ci_width']:>8.4f}")

    print("-" * 74)
    ci = f"[{m['ci_low']:.3f}, {m['ci_high']:.3f}]"
    print(f"{'MEAN':<13}{'':>20}{m['auroc']:>9.4f}{ci:>20}{m['ci_width']:>8.4f}")

    # 논문과 비교
    print(f"\n논문(PatchCore-1%) 평균 image AUROC {PAPER_MEAN:.3f}")
    if m["ci_low"] <= PAPER_MEAN <= m["ci_high"]:
        print(f"  -> 95% 구간 [{m['ci_low']:.3f}, {m['ci_high']:.3f}] 안에 포함된다.")
        print("     표본 노이즈 범위 안이므로 '차이가 있다'고 말할 근거가 없다.")
    else:
        gap = PAPER_MEAN - m["auroc"]
        print(f"  -> 95% 구간 [{m['ci_low']:.3f}, {m['ci_high']:.3f}] 밖이다.")
        print(f"     차이 {gap:+.4f}는 표본 노이즈만으로 설명되지 않는다.")

    # 해상도 경고
    print(f"\n측정 해상도 (쌍 1개가 뒤집힐 때의 AUROC 변화)")
    worst = sorted(cats.items(), key=lambda x: -x[1]["resolution"])[:3]
    for cat, r in worst:
        print(f"  {cat:<13}1/{r['n_pairs']:<6} = {r['resolution']:.4f}"
              f"   (정상 {r['n_normal']}장 x 이상 {r['n_anomaly']}장)")
    print("  -> 이보다 작은 자릿수의 차이는 보고해도 의미가 없다.")

    # AUROC 1.0 카테고리
    perfect = [c for c, r in cats.items() if r["auroc"] >= 1.0]
    if perfect:
        print(f"\nAUROC 1.000 카테고리: {', '.join(perfect)}")
        for c in perfect:
            r = cats[c]
            print(f"  {c:<13}CI [{r['ci_low']:.3f}, {r['ci_high']:.3f}]"
                  f"  <- 상한이 1.0에 막혀 구간이 한쪽으로만 열린다")
        print("  -> '이 표본 크기로는 오류를 관측하지 못했다'로 읽어야 함")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if not CACHE_PATH.exists():
        raise SystemExit(f"점수 캐시가 없습니다: {CACHE_PATH}\n"
                         "먼저 실행: python threshold_sweep.py")

    cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    results = run(cache, args.n_boot, args.seed)
    print_report(results, args.n_boot)

    OUT_PATH.write_text(json.dumps(
        {"n_boot": args.n_boot, "seed": args.seed, "results": results},
        indent=2), encoding="utf-8")
    print(f"\n저장: {OUT_PATH}")
