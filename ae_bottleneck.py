import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import torch.nn as nn
import yaml
from loguru import logger
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from torchvision.datasets import ImageFolder

from models.autoencoder.model import AutoEncoder


SEED = 42
HOLDOUT_RATIO = 0.2
HOLDOUT_PERCENTILE = 99.0
LATENT_DIMS = [512, 32, 2, 128, 8]       
OUT_PATH = Path("results/metrics/_ae_bottleneck.json")


def set_seed(seed: int = SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)


def ae_transform(image_size: int):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
    ])


def get_splits(config: dict):
    d = config["data"]
    train_dir = Path(d["root"]) / d["category"] / "train"
    dataset = ImageFolder(root=str(train_dir), transform=ae_transform(d["image_size"]))

    n_hold = max(1, int(len(dataset) * HOLDOUT_RATIO))
    g = torch.Generator().manual_seed(SEED)
    bank_set, hold_set = random_split(dataset, [len(dataset) - n_hold, n_hold], generator=g)

    base = hold_set.dataset
    hold_paths = [base.samples[i][0] for i in hold_set.indices]
    return bank_set, hold_paths


def train_ae(latent_dim: int, bank_set, cfg: dict, device) -> AutoEncoder:
    set_seed()
    model = AutoEncoder(latent_dim=latent_dim).to(device)

    loader = DataLoader(bank_set, batch_size=cfg["batch_size"],
                        shuffle=True, num_workers=cfg["num_workers"])
    opt  = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    crit = nn.MSELoss()

    model.train()
    t0 = time.time()

    for ep in range(1, cfg["epochs"] + 1):
        total = 0.0
        for images, _ in loader:
            images = images.to(device)
            opt.zero_grad()
            loss = crit(model(images), images)
            loss.backward()
            opt.step()
            total += loss.item() * len(images)

        if ep == 1 or ep % 50 == 0 or ep == cfg["epochs"]:
            el = time.time() - t0
            logger.info(f"    epoch {ep:>4}/{cfg['epochs']} | loss={total / len(bank_set):.6f}"
                        f" | {el:.0f}s 경과 (예상 총 {el / ep * cfg['epochs']:.0f}s)")

    model.eval()
    return model


@torch.no_grad()
def error_map(model: AutoEncoder, path: str, transform, device):
    t = transform(Image.open(path).convert("RGB")).unsqueeze(0).to(device)
    recon = model(t)
    return ((t - recon) ** 2).mean(dim=1)[0].cpu().numpy()


def load_gt(root: Path, defect: str, stem: str, size: int) -> np.ndarray:
    p = root / "ground_truth" / defect / f"{stem}_mask.png"
    m = Image.open(p).convert("L").resize((size, size), Image.NEAREST)
    return (np.array(m) > 0).astype(np.uint8)


def evaluate_ae(model, hold_paths, test_paths, root: Path, size: int, device) -> dict:
    tf = ae_transform(size)

    hold_max  = np.array([error_map(model, p, tf, device).max()  for p in hold_paths])
    hold_mean = np.array([error_map(model, p, tf, device).mean() for p in hold_paths])

    s_max, s_mean, labels = [], [], []
    pix_s, pix_l = [], []

    for p in test_paths:
        em = error_map(model, p, tf, device)
        defect = Path(p).parent.name
        is_bad = defect != "good"

        s_max.append(float(em.max()))
        s_mean.append(float(em.mean()))
        labels.append(int(is_bad))

        gt = (load_gt(root, defect, Path(p).stem, size) if is_bad
              else np.zeros((size, size), np.uint8))
        pix_s.append(em.ravel().astype(np.float32))
        pix_l.append(gt.ravel())

    labels = np.array(labels)
    out = {}

    for name, scores, hold in (("max", np.array(s_max), hold_max),
                               ("mean", np.array(s_mean), hold_mean)):
        thr = float(np.percentile(hold, HOLDOUT_PERCENTILE))
        normal, anomaly = scores[labels == 0], scores[labels == 1]
        out[name] = {
            "image_auroc"      : float(roc_auc_score(labels, scores)),
            "threshold"        : thr,
            "recall_at_thr"    : float((anomaly >= thr).mean()),
            "fpr_at_thr"       : float((normal  >= thr).mean()),
            "recall_at_zero_fp": float((anomaly > normal.max()).mean()),
            "score_normal_mean" : float(normal.mean()),
            "score_anomaly_mean": float(anomaly.mean()),
        }

    out["pixel_auroc"] = float(
        roc_auc_score(np.concatenate(pix_l), np.concatenate(pix_s)))
    out["holdout_recon_mse"] = float(hold_mean.mean())
    return out


def main(args):
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    config["data"]["category"] = args.category

    cat    = args.category
    size   = config["data"]["image_size"]
    root   = Path(config["data"]["root"]) / cat
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bank_set, hold_paths = get_splits(config)
    test_paths = [str(p) for p in sorted((root / "test").rglob("*.png"))]

    input_dim = 3 * size * size
    logger.info(f"[{cat}] bank {len(bank_set)}장 / holdout {len(hold_paths)}장 "
                f"/ test {len(test_paths)}장 | device={device}")
    logger.info(f"입력 차원 {input_dim:,}")

    train_cfg = {
        "epochs"     : args.epochs,
        "batch_size" : config.get("autoencoder", {}).get("batch_size", 32),
        "lr"         : config.get("autoencoder", {}).get("learning_rate", 1e-4),
        "num_workers": config.get("runtime", {}).get("num_workers", 4),
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    prev = json.loads(OUT_PATH.read_text(encoding="utf-8")) if OUT_PATH.exists() else {}
    results = prev.get(cat, {})

    for ld in (args.latent_dims or LATENT_DIMS):
        bottleneck = ld * 16 * 16
        logger.info(f"\n=== latent_dim={ld} | 병목 {bottleneck:,}차원 "
                    f"| 압축률 {input_dim / bottleneck:.1f}x ===")

        model = train_ae(ld, bank_set, train_cfg, device)
        r = evaluate_ae(model, hold_paths, test_paths, root, size, device)
        r["latent_dim"]     = ld
        r["bottleneck_dim"] = bottleneck
        r["compression"]    = round(input_dim / bottleneck, 2)
        r["epochs"]         = args.epochs
        results[str(ld)] = r

        logger.info(f"  -> image AUROC(max)={r['max']['image_auroc']:.4f} "
                    f"| (mean)={r['mean']['image_auroc']:.4f} "
                    f"| pixel={r['pixel_auroc']:.4f} "
                    f"| 복원 MSE={r['holdout_recon_mse']:.6f}")

        prev[cat] = results
        OUT_PATH.write_text(json.dumps(prev, indent=2), encoding="utf-8")

    # 리포트
    print(f"\n{'=' * 82}")
    print(f"AutoEncoder 병목 크기 제거 실험 | {cat} | {args.epochs} epochs")
    print(f"{'=' * 82}")
    print(f"{'latent':>7}{'병목차원':>11}{'압축률':>8}{'복원MSE':>11}"
          f"{'AUROC(max)':>12}{'AUROC(mean)':>13}{'pixel AUROC':>13}")
    print("-" * 82)
    for ld in sorted(results, key=lambda x: -int(x)):
        r = results[ld]
        print(f"{ld:>7}{r['bottleneck_dim']:>11,}{r['compression']:>8.1f}"
              f"{r['holdout_recon_mse']:>11.6f}"
              f"{r['max']['image_auroc']:>12.4f}{r['mean']['image_auroc']:>13.4f}"
              f"{r['pixel_auroc']:>13.4f}")
    print("-" * 82)
    print("AUROC 0.5 = 무작위. 0.5 미만은 정상에 더 높은 이상 점수를 준다.")
    print(f"\n저장: {OUT_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", default="carpet")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--latent-dims", type=int, nargs="*", default=None)
    main(parser.parse_args())
    