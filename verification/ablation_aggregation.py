import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import yaml
from loguru import logger
from PIL import Image
from sklearn.metrics import roc_auc_score

from models.patchcore.model import PatchCore, build_transform


MVTEC_CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather",
    "metal_nut", "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper",
]

TOPK_VALUES = [3, 5, 10, 25, 50, 100]
N_REWEIGHT_NEIGHBORS = 4         
HOLDOUT_PERCENTILE = 99.0

OUT_PATH = Path("results/metrics/_ablation_aggregation.json")


# 모델 로드
def load_model(config: dict) -> PatchCore:
    cat    = config["data"]["category"]
    size   = config["data"]["image_size"]
    pc_cfg = config["patchcore"]

    path = Path(config["results"]["checkpoints"]) / f"patchcore_{cat}_{size}.npy"
    if not path.exists():
        raise FileNotFoundError(f"Memory Bank 없음: {path}")

    model = PatchCore(
        backbone          = pc_cfg["backbone"],
        layers            = pc_cfg["layers"],
        coreset_ratio     = pc_cfg["coreset_ratio"],
        neighborhood_size = pc_cfg.get("neighborhood_size", 3),
    )
    model.load(str(path), expect={"category": cat, "image_size": size,
                                  "backbone": pc_cfg["backbone"]})
    return model, path


def holdout_paths(bank_path: Path) -> list:
    p = bank_path.with_name(
        bank_path.name.replace("patchcore_", "holdout_").replace(".npy", ".json"))
    return json.loads(p.read_text(encoding="utf-8"))


# bank 내부 b-최근접 이웃 (재가중용, 카테고리당 1회)
def bank_knn(bank: torch.Tensor, b: int) -> torch.Tensor:
    """각 bank 점의 b-최근접 이웃 인덱스. 자기 자신이 0번으로 포함된다."""
    idx = []
    for i in range(0, len(bank), 1024):
        d = torch.cdist(bank[i:i + 1024], bank)
        idx.append(d.topk(b, dim=1, largest=False).indices)
    return torch.cat(idx)


# 이미지 1장의 패치 거리와 재가중 점수
def image_patch_scores(model: PatchCore, path: str, transform,
                       knn_idx: torch.Tensor):
    t = transform(Image.open(path).convert("RGB")).unsqueeze(0).to(model.device)
    patches, _ = model._extract_features(t)
    patches = patches.float()

    d = torch.cdist(patches, model.bank_t)          # 
    min_d, min_i = d.min(dim=1)

    # --- 논문 식 (7) 재가중 ---
    i_star = int(torch.argmax(min_d))
    s      = float(min_d[i_star])
    m_star = int(min_i[i_star])

    nb     = knn_idx[m_star]                        
    d_nb   = d[i_star, nb]                          
    shift  = float(d_nb.min())                      
    w      = 1.0 - float(torch.exp(torch.tensor(s - shift)) /
                         torch.exp(d_nb - shift).sum())
    s_rw   = w * s

    return min_d.cpu().numpy(), s_rw


def aggregate(patch_scores: np.ndarray, s_rw: float) -> dict:
    srt = np.sort(patch_scores)[::-1]
    out = {"max": float(srt[0]), "mean": float(patch_scores.mean()),
           "reweight": s_rw}
    for k in TOPK_VALUES:
        if k <= len(srt):
            out[f"topk-{k}"] = float(srt[:k].mean())
    return out


def run_category(cat: str, base_config: dict) -> dict:
    config = json.loads(json.dumps(base_config))
    config["data"]["category"] = cat
    size = config["data"]["image_size"]

    model, bank_path = load_model(config)
    transform = build_transform(size)
    knn_idx   = bank_knn(model.bank_t, N_REWEIGHT_NEIGHBORS)

    root   = Path(config["data"]["root"]) / cat
    holds  = holdout_paths(bank_path)
    tests  = [str(p) for p in sorted((root / "test").rglob("*.png"))]

    logger.info(f"[{cat}] holdout {len(holds)}장 / test {len(tests)}장")

    hold_agg, test_agg, labels = [], [], []

    for p in holds:
        ps, rw = image_patch_scores(model, p, transform, knn_idx)
        hold_agg.append(aggregate(ps, rw))

    for i, p in enumerate(tests, 1):
        ps, rw = image_patch_scores(model, p, transform, knn_idx)
        test_agg.append(aggregate(ps, rw))
        labels.append(int(Path(p).parent.name != "good"))
        if i % 50 == 0:
            logger.info(f"  {i}/{len(tests)}")

    labels  = np.array(labels)
    methods = list(test_agg[0].keys())
    out     = {}

    for m in methods:
        hs = np.array([a[m] for a in hold_agg])
        ts = np.array([a[m] for a in test_agg])
        thr = float(np.percentile(hs, HOLDOUT_PERCENTILE))

        normal, anomaly = ts[labels == 0], ts[labels == 1]
        out[m] = {
            "image_auroc"      : float(roc_auc_score(labels, ts)),
            "threshold"        : thr,
            "recall_at_thr"    : float((anomaly >= thr).mean()),
            "fpr_at_thr"       : float((normal  >= thr).mean()),
            "recall_at_zero_fp": float((anomaly > normal.max()).mean()),
        }
    return out


def print_category(cat: str, res: dict, baseline: str = "max") -> None:
    base = res[baseline]["image_auroc"]
    print(f"\n[{cat}]")
    print(f"{'집계':<12}{'image AUROC':>13}{'vs max':>10}"
          f"{'R@thr':>8}{'FPR@thr':>9}{'R@FPR0':>9}")
    print("-" * 64)
    for m, r in res.items():
        delta = r["image_auroc"] - base
        mark  = "  <- 현재" if m == baseline else ""
        print(f"{m:<12}{r['image_auroc']:>13.4f}{delta:>+10.4f}"
              f"{r['recall_at_thr']:>8.3f}{r['fpr_at_thr']:>9.3f}"
              f"{r['recall_at_zero_fp']:>9.3f}{mark}")


def print_summary(all_res: dict) -> None:
    methods = list(next(iter(all_res.values())).keys())
    print(f"\n\n{'=' * 64}")
    print(f"집계 방식별 평균 ({len(all_res)}개 카테고리)")
    print(f"{'집계':<12}{'평균 AUROC':>13}{'vs max':>10}"
          f"{'평균 FPR@thr':>14}{'최저점 AUROC':>12}")
    print("-" * 64)

    base = np.mean([r["max"]["image_auroc"] for r in all_res.values()])
    for m in methods:
        aurocs = [r[m]["image_auroc"] for r in all_res.values()]
        fprs   = [r[m]["fpr_at_thr"]  for r in all_res.values()]
        mark   = "  <- 현재" if m == "max" else ""
        print(f"{m:<12}{np.mean(aurocs):>13.4f}{np.mean(aurocs) - base:>+10.4f}"
              f"{np.mean(fprs):>14.3f}{min(aurocs):>12.4f}{mark}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--categories", nargs="*", default=None)
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        base_config = yaml.safe_load(f)

    cats = args.categories or MVTEC_CATEGORIES
    all_res = {}

    for cat in cats:
        try:
            all_res[cat] = run_category(cat, base_config)
            print_category(cat, all_res[cat])
        except FileNotFoundError as e:
            logger.error(f"[{cat}] 건너뜀: {e}")

    if len(all_res) > 1:
        print_summary(all_res)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    prev = json.loads(OUT_PATH.read_text(encoding="utf-8")) if OUT_PATH.exists() else {}
    prev.update(all_res)
    OUT_PATH.write_text(json.dumps(prev, indent=2), encoding="utf-8")
    print(f"\n저장: {OUT_PATH}")