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
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score
from sklearn.random_projection import SparseRandomProjection

from models.patchcore.model import PatchCore, build_transform
from models.patchcore.train import get_dataloaders, images_only, set_seed, SEED


HOLDOUT_PERCENTILE = 99.0
OUT_PATH = Path("results/metrics/_ablation_bank_size.json")


# greedy coreset: 선택 순서를 그대로 반환 (model.py와 동일한 난수 경로)
def greedy_order(features: np.ndarray, n_select: int, seed: int = SEED) -> np.ndarray:
    reducer = SparseRandomProjection(n_components=128, random_state=seed)
    reduced = torch.from_numpy(
        np.asarray(reducer.fit_transform(features), dtype=np.float32))

    rng   = np.random.default_rng(seed)
    start = int(rng.integers(len(reduced)))

    selected = [start]
    min_dist = torch.cdist(reduced, reduced[start:start + 1]).squeeze(1)

    for i in range(1, n_select):
        nxt = int(torch.argmax(min_dist))
        selected.append(nxt)
        d = torch.cdist(reduced, reduced[nxt:nxt + 1]).squeeze(1)
        min_dist = torch.minimum(min_dist, d)

        if i % 1000 == 0:
            logger.info(f"  greedy {i}/{n_select} | max_min_dist={float(min_dist.max()):.4f}")

    return np.array(selected)


# 특징 추출
def extract_bank_features(model: PatchCore, loader) -> np.ndarray:
    feats = []
    for images in images_only(loader):
        patches, _ = model._extract_features(images.to(model.device))
        feats.append(patches.cpu().numpy().astype(np.float32))
    return np.concatenate(feats, axis=0)


def extract_query_features(model: PatchCore, paths: list, transform):
    """이미지별 (patches, (H, W))를 모아 하나의 배열로. 이미지 경계 인덱스도 반환."""
    chunks, shapes = [], []
    for p in paths:
        t = transform(Image.open(p).convert("RGB")).unsqueeze(0)
        patches, (_, H, W) = model._extract_features(t.to(model.device))
        chunks.append(patches.cpu().numpy().astype(np.float32))
        shapes.append((H, W))
    return np.concatenate(chunks, axis=0), shapes


# prefix별 최근접 거리
def prefix_min_distances(queries: np.ndarray, bank: np.ndarray,
                         sizes: list, chunk: int = 2048) -> dict:
    """bank가 중첩이므로 전체 거리 행렬 하나에서 각 크기의 최근접 거리를 모두 얻는다."""
    q = torch.from_numpy(queries)
    b = torch.from_numpy(bank)
    out = {m: [] for m in sizes}

    for i in range(0, len(q), chunk):
        d = torch.cdist(q[i:i + chunk], b)       # (c, max_size)
        for m in sizes:
            out[m].append(d[:, :m].min(dim=1).values)

    return {m: torch.cat(v).numpy() for m, v in out.items()}


def split_by_image(flat: np.ndarray, shapes: list) -> list:
    """평탄화된 패치 거리를 이미지별 (H, W) 맵으로 되돌린다."""
    maps, off = [], 0
    for (H, W) in shapes:
        n = H * W
        maps.append(flat[off:off + n].reshape(H, W))
        off += n
    return maps


# 평가
def load_gt(root: Path, defect: str, stem: str, size: int) -> np.ndarray:
    p = root / "ground_truth" / defect / f"{stem}_mask.png"
    m = Image.open(p).convert("L").resize((size, size), Image.NEAREST)
    return (np.array(m) > 0).astype(np.uint8)


def evaluate_size(hold_maps, test_maps, test_paths, root: Path,
                  size: int, with_pixel: bool) -> dict:
    hold_scores = np.array([m.max() for m in hold_maps])
    thr = float(np.percentile(hold_scores, HOLDOUT_PERCENTILE))

    scores, labels = [], []
    pix_s, pix_l = [], []

    for dmap, p in zip(test_maps, test_paths):
        defect = Path(p).parent.name
        is_bad = defect != "good"
        scores.append(float(dmap.max()))
        labels.append(int(is_bad))

        if with_pixel:
            up = torch.nn.functional.interpolate(
                torch.from_numpy(dmap)[None, None], size=(size, size),
                mode="bilinear", align_corners=False)[0, 0].numpy()
            up = gaussian_filter(up, sigma=4)
            gt = (load_gt(root, defect, Path(p).stem, size) if is_bad
                  else np.zeros((size, size), np.uint8))
            pix_s.append(up.ravel().astype(np.float32))
            pix_l.append(gt.ravel())

    scores, labels = np.array(scores), np.array(labels)
    normal, anomaly = scores[labels == 0], scores[labels == 1]
    thr_zero = float(normal.max())

    out = {
        "image_auroc"      : float(roc_auc_score(labels, scores)),
        "threshold"        : thr,
        "recall_at_thr"    : float((anomaly >= thr).mean()),
        "fpr_at_thr"       : float((normal  >= thr).mean()),
        "recall_at_zero_fp": float((anomaly > thr_zero).mean()),
    }
    if with_pixel:
        out["pixel_auroc"] = float(
            roc_auc_score(np.concatenate(pix_l), np.concatenate(pix_s)))
    return out


def main(args):
    set_seed()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    config["data"]["category"] = args.category

    cat    = args.category
    size   = config["data"]["image_size"]
    pc_cfg = config["patchcore"]
    root   = Path(config["data"]["root"]) / cat

    model = PatchCore(
        backbone          = pc_cfg["backbone"],
        layers            = pc_cfg["layers"],
        coreset_ratio     = pc_cfg["coreset_ratio"],
        neighborhood_size = pc_cfg.get("neighborhood_size", 3),
        seed              = SEED,
    )

    # 1) train.py와 동일한 분할 (같은 시드 -> 같은 holdout)
    bank_loader, hold_set = get_dataloaders(config)
    hold_paths = [hold_set.dataset.samples[i][0] for i in hold_set.indices]
    test_paths = [str(p) for p in sorted((root / "test").rglob("*.png"))]

    logger.info(f"[{cat}] bank {len(bank_loader.dataset)}장 / "
                f"holdout {len(hold_paths)}장 / test {len(test_paths)}장")

    # 2) 특징 추출 (1회만)
    logger.info("bank 특징 추출")
    bank_feats = extract_bank_features(model, bank_loader)
    n_total = len(bank_feats)
    current = int(n_total * pc_cfg["coreset_ratio"])
    logger.info(f"전체 패치 {n_total} | 현재 설정(ratio={pc_cfg['coreset_ratio']}) -> {current}개")

    sizes = sorted(set(args.sizes or [current, 1000, 1500, 2000, 3000, 4000, 6000]))
    sizes = [m for m in sizes if m <= n_total]
    max_size = max(sizes)

    transform = build_transform(size)
    logger.info("holdout / test 특징 추출")
    hold_q, hold_shapes = extract_query_features(model, hold_paths, transform)
    test_q, test_shapes = extract_query_features(model, test_paths, transform)

    # 3) greedy를 최대 크기까지 한 번만 (중첩이므로 prefix로 모든 크기 커버)
    logger.info(f"greedy coreset: {n_total} -> {max_size} (한 번만 수행)")
    order = greedy_order(bank_feats, max_size, seed=SEED)
    bank_full = bank_feats[order]

    # 4) prefix별 거리 -> 크기별 평가
    logger.info("거리 계산 (prefix 공유)")
    hold_d = prefix_min_distances(hold_q, bank_full, sizes)
    test_d = prefix_min_distances(test_q, bank_full, sizes)

    results = {}
    for m in sizes:
        hm = split_by_image(hold_d[m], hold_shapes)
        tm = split_by_image(test_d[m], test_shapes)
        r = evaluate_size(hm, tm, test_paths, root, size, not args.no_pixel)
        r["bank_size"] = m
        r["bank_mb"]   = round(m * bank_full.shape[1] * 4 / 1024**2, 2)
        r["ratio"]     = round(m / n_total, 4)
        results[m] = r
        logger.info(f"  bank={m:>5} | image AUROC={r['image_auroc']:.4f}")

    # 5) 리포트
    print(f"\n{'=' * 78}")
    print(f"Memory Bank 크기 제거 test | {cat} | 전체 패치 {n_total}")
    print(f"{'=' * 78}")
    print(f"{'bank':>7}{'비율':>8}{'MB':>8}{'image AUROC':>13}{'pixel AUROC':>13}"
          f"{'R@thr':>8}{'FPR@thr':>9}{'R@FPR0':>9}")
    print("-" * 78)
    for m in sizes:
        r = results[m]
        mark = "  <- 현재" if m == current else ""
        print(f"{m:>7}{r['ratio']:>8.3f}{r['bank_mb']:>8.1f}"
              f"{r['image_auroc']:>13.4f}"
              f"{r.get('pixel_auroc', float('nan')):>13.4f}"
              f"{r['recall_at_thr']:>8.3f}{r['fpr_at_thr']:>9.3f}"
              f"{r['recall_at_zero_fp']:>9.3f}{mark}")
    print("-" * 78)

    base = results[sizes[0]]["image_auroc"]
    best = max(results.values(), key=lambda r: r["image_auroc"])
    print(f"\n최소 크기({sizes[0]}) AUROC {base:.4f}"
          f"  ->  최고 bank={best['bank_size']} AUROC {best['image_auroc']:.4f}"
          f"  ({best['image_auroc'] - base:+.4f})")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    prev = json.loads(OUT_PATH.read_text(encoding="utf-8")) if OUT_PATH.exists() else {}
    prev[cat] = {"n_total_patches": n_total, "current_size": current,
                 "results": {str(k): v for k, v in results.items()}}
    OUT_PATH.write_text(json.dumps(prev, indent=2), encoding="utf-8")
    print(f"\n저장: {OUT_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", default="toothbrush")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--sizes", type=int, nargs="*", default=None)
    parser.add_argument("--no-pixel", action="store_true")
    main(parser.parse_args())
