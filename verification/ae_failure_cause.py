import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import yaml
from loguru import logger
from PIL import Image
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from models.autoencoder.inference import AnomalyDetector


OUT_PATH = Path("results/metrics/_ae_failure_cause.json")


def texture_energy(path: str, size: int) -> float:
    g = np.asarray(Image.open(path).convert("L").resize((size, size)),
                   dtype=np.float32) / 255.0
    dx = np.abs(np.diff(g, axis=1)).mean()
    dy = np.abs(np.diff(g, axis=0)).mean()
    return float(dx + dy)


def load_gt(root: Path, defect: str, stem: str, size: int) -> np.ndarray:
    p = root / "ground_truth" / defect / f"{stem}_mask.png"
    m = Image.open(p).convert("L").resize((size, size), Image.NEAREST)
    return (np.array(m) > 0).astype(bool)


def main(args):
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    config["data"]["category"] = args.category

    cat  = args.category
    size = config["data"]["image_size"]
    root = Path(config["data"]["root"]) / cat

    det = AnomalyDetector(config)
    logger.info(f"[{cat}] 저장된 AutoEncoder로 측정 (학습 없음)")

    rows = []
    for p in sorted((root / "test").rglob("*.png")):
        em     = det.raw_score_map(str(p))[1]         
        defect = p.parent.name
        is_bad = defect != "good"

        row = {
            "path"      : str(p),
            "is_anomaly": int(is_bad),
            "mean_err"  : float(em.mean()),
            "max_err"   : float(em.max()),
            "texture"   : texture_energy(str(p), size),
        }

        if is_bad:
            gt = load_gt(root, defect, p.stem, size)
            if em.shape != gt.shape:                    # 해상도 보정
                gt = np.asarray(Image.fromarray(gt.astype(np.uint8) * 255)
                                .resize(em.shape[::-1], Image.NEAREST)) > 0
            row["area_frac"]   = float(gt.mean())
            row["err_inside"]  = float(em[gt].mean())
            row["err_outside"] = float(em[~gt].mean())

        rows.append(row)

    labels   = np.array([r["is_anomaly"] for r in rows])
    mean_err = np.array([r["mean_err"]   for r in rows])
    texture  = np.array([r["texture"]    for r in rows])
    bad      = [r for r in rows if r["is_anomaly"]]

    print(f"\n{'=' * 70}")
    print(f"AutoEncoder 실패 원인 측정 | {cat} | 정상 {int((labels==0).sum())}장 "
          f"/ 이상 {int(labels.sum())}장")
    print(f"{'=' * 70}")

    # (1) 같은 이미지 안: 마스크 안쪽 vs 바깥쪽
    ins  = np.array([r["err_inside"]  for r in bad])
    outs = np.array([r["err_outside"] for r in bad])
    win  = int((ins > outs).sum())
    print(f"\n(1) 같은 이미지 안에서 결함 영역의 오차")
    print(f"    안쪽 평균 {ins.mean():.6f} | 바깥쪽 평균 {outs.mean():.6f}"
          f" | 비율 {ins.mean()/outs.mean():.3f}")
    print(f"    안쪽 > 바깥쪽인 이미지: {win}/{len(bad)}장 ({win/len(bad):.1%})")
    print(f"    -> 오차 맵 자체는 결함을 {'짚고 있다' if win > len(bad)/2 else '짚지 못한다'}")

    # (2) 결함 면적 vs 이미지 전체 오차
    area = np.array([r["area_frac"] for r in bad])
    berr = np.array([r["mean_err"]  for r in bad])
    rho2, p2 = spearmanr(area, berr)
    print(f"\n(2) 결함 면적 vs 이미지 전체 평균 오차 (이상 이미지 {len(bad)}장)")
    print(f"    Spearman rho = {rho2:+.3f} (p = {p2:.2g})")
    print(f"    -> 결함이 클수록 복원이 "
          f"{'쉬워진다' if rho2 < 0 else '어려워진다'}")

    # (3) 텍스처 복잡도 vs 평균 오차
    rho3, p3 = spearmanr(texture, mean_err)
    rho3n, _ = spearmanr(texture[labels == 0], mean_err[labels == 0])
    print(f"\n(3) 텍스처 복잡도 vs 평균 오차")
    print(f"    전체     스피어만 = {rho3:+.3f} (p = {p3:.2g})")
    print(f"    정상만   스피어만 = {rho3n:+.3f}")
    print(f"    정상 복잡도 평균 {texture[labels==0].mean():.5f} | "
          f"이상 {texture[labels==1].mean():.5f}")

    # (4) 복잡도를 통제한 잔차로 다시 AUROC
    tn, en = texture[labels == 0], mean_err[labels == 0]
    slope, intercept = np.polyfit(tn, en, 1)
    resid = mean_err - (slope * texture + intercept)

    auroc_raw   = roc_auc_score(labels, mean_err)
    auroc_resid = roc_auc_score(labels, resid)
    ss_tot = ((en - en.mean()) ** 2).sum()
    ss_res = ((en - (slope * tn + intercept)) ** 2).sum()
    r2 = 1 - ss_res / ss_tot

    print(f"\n(4) 텍스처 복잡도를 통제했을 때")
    print(f"    정상 이미지에서 복잡도가 설명하는 오차 분산: R^2 = {r2:.3f}")
    print(f"    원래 평균 오차 : {auroc_raw:.4f}")
    print(f"    복잡도 통제 잔차: {auroc_resid:.4f}   "
          f"({auroc_resid - auroc_raw:+.4f})")
    if auroc_raw < 0.5 <= auroc_resid:
        print("    -> 역전이 사라졌다. 텍스처 복잡도가 교란 변수였음이 확인된다.")
    elif auroc_resid > auroc_raw:
        print("    -> 역전이 완화됐다. 복잡도가 부분적인 교란 변수다.")
    else:
        print("    -> 복잡도로 설명되지 않는다. 다른 원인을 찾아야 한다.")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    prev = json.loads(OUT_PATH.read_text(encoding="utf-8")) if OUT_PATH.exists() else {}
    prev[cat] = {
        "n_normal"   : int((labels == 0).sum()),
        "n_anomaly"  : int(labels.sum()),
        "inside_vs_outside": {
            "mean_inside" : float(ins.mean()),
            "mean_outside": float(outs.mean()),
            "n_inside_greater": win, "n_total": len(bad),
        },
        "area_vs_error"   : {"spearman": float(rho2), "p": float(p2)},
        "texture_vs_error": {"spearman_all": float(rho3),
                             "spearman_normal": float(rho3n),
                             "texture_normal_mean": float(texture[labels==0].mean()),
                             "texture_anomaly_mean": float(texture[labels==1].mean())},
        "controlled": {"r2_normal": float(r2),
                       "auroc_raw": float(auroc_raw),
                       "auroc_residual": float(auroc_resid)},
    }
    OUT_PATH.write_text(json.dumps(prev, indent=2), encoding="utf-8")
    print(f"\n저장: {OUT_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", default="carpet")
    parser.add_argument("--config", default="config/config.yaml")
    main(parser.parse_args())