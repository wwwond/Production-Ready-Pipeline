"""
PatchCore 특징 추출기 ONNX 변환 및 전후 비교
---------------------------------------------
PatchCore 추론은 세 단계로 되어 있다.
  (1) 전처리        : 이미지 열기, 리사이즈, 정규화        -- 변환 대상 아님
  (2) 특징 추출     : WideResNet50-2                      -- ONNX 변환 대상
  (3) 최근접 거리   : Memory Bank 와의 cdist + min         -- 변환 대상 아님

ONNX로 바꾸는 것은 (2)뿐이다. 따라서 (2)가 2배 빨라져도 전체가 2배 빨라지지는
않는다. 전체 이득은 (2)가 차지하는 비중만큼 희석된다(암달의 법칙).
"특징 추출기가 N배 빨라졌다"와 "추론이 N배 빨라졌다"는 다른 주장이므로
세 단계를 각각 재서 둘을 구분해 보고한다.

측정 항목
  1. 수치 일치   : PyTorch 출력과 ONNX 출력의 최대 절대 오차
  2. 단계별 지연 : 전처리 / 특징 추출 / 거리 계산 (워밍업 후 p50·p95)
  3. 전체 지연   : 세 단계 합. 백엔드별 비교
  4. AUROC       : 두 백엔드로 같은 테스트셋을 평가해 비교
  5. 파일 크기

실행:
    python verification/onnx_benchmark.py --category carpet --threads 4
    python verification/onnx_benchmark.py --category carpet --skip-auroc
"""

import argparse
import json
import os
import shutil
import tempfile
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

from models.patchcore.model import PatchCore, build_transform

OPSET = 17
OUT_PATH = Path("results/metrics/_onnx_benchmark.json")
ONNX_DIR = Path("results/onnx")


# --------------------------------------------------------------------- #
# ONNX로 내보낼 래퍼: hook 없이 중간 출력을 직접 계산한다
# --------------------------------------------------------------------- #
class PatchFeatureExtractor(nn.Module):
    """입력 이미지 -> 패치 특징 맵 (B, C2+C3, H, W).
    model.py의 _extract_features와 동일한 연산."""

    def __init__(self, backbone: nn.Module, neighborhood_size: int = 3):
        super().__init__()
        self.stem = nn.Sequential(
            backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool
        )
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.k = neighborhood_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x  = self.stem(x)
        x  = self.layer1(x)
        f2 = self.layer2(x)
        f3 = self.layer3(f2)

        f3 = nn.functional.interpolate(
            f3, size=f2.shape[2:], mode="bilinear", align_corners=False)

        if self.k > 1:
            f2 = nn.functional.avg_pool2d(f2, self.k, stride=1, padding=self.k // 2)
            f3 = nn.functional.avg_pool2d(f3, self.k, stride=1, padding=self.k // 2)

        return torch.cat([f2, f3], dim=1)


def to_patches(feat: np.ndarray) -> np.ndarray:
    """(B, C, H, W) -> (B*H*W, C). model.py와 같은 순서."""
    B, C, H, W = feat.shape
    return feat.transpose(0, 2, 3, 1).reshape(B * H * W, C)


# --------------------------------------------------------------------- #
def export_onnx(extractor: nn.Module, size: int, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 3, size, size)

    torch.onnx.export(
        extractor, dummy, str(path),
        input_names=["image"], output_names=["patch_features"],
        dynamic_axes={"image": {0: "batch"}, "patch_features": {0: "batch"}},
        opset_version=OPSET, do_constant_folding=True,
        dynamo=False,
    )
    logger.info(f"ONNX 내보내기 완료: {path} ({path.stat().st_size / 1024**2:.1f} MB)")


def numeric_check(extractor, sess, images: torch.Tensor) -> dict:
    with torch.no_grad():
        ref = extractor(images).numpy()
    got = sess.run(None, {"image": images.numpy()})[0]

    diff = np.abs(ref - got)
    scale = np.abs(ref).mean()
    return {
        "max_abs_diff" : float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "feature_scale": float(scale),
        "relative_max" : float(diff.max() / (scale + 1e-12)),
    }


def measure_latency(fn, sample, n_warmup: int = 5, n_runs: int = 30) -> dict:
    for _ in range(n_warmup):
        fn(sample)
    ts = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        fn(sample)
        ts.append((time.perf_counter() - t0) * 1000)
    ts = np.array(ts)
    return {"p50_ms": float(np.percentile(ts, 50)),
            "p95_ms": float(np.percentile(ts, 95)),
            "mean_ms": float(ts.mean()),
            "n_runs": n_runs}


def auroc_with(feature_fn, paths, transform, bank_t) -> tuple:
    scores, labels = [], []
    for p in paths:
        t = transform(Image.open(p).convert("RGB")).unsqueeze(0)
        feat = feature_fn(t)
        q = torch.from_numpy(to_patches(feat).astype(np.float32))
        d = torch.cdist(q, bank_t).min(dim=1).values
        scores.append(float(d.max()))
        labels.append(int(Path(p).parent.name != "good"))
    return np.array(scores), np.array(labels)


# --------------------------------------------------------------------- #
def main(args):
    import onnxruntime as ort

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    config["data"]["category"] = args.category

    cat    = args.category
    size   = config["data"]["image_size"]
    pc_cfg = config["patchcore"]
    root   = Path(config["data"]["root"]) / cat

    # 1) 모델 준비
    model = PatchCore(
        backbone          = pc_cfg["backbone"],
        layers            = pc_cfg["layers"],
        coreset_ratio     = pc_cfg["coreset_ratio"],
        neighborhood_size = pc_cfg.get("neighborhood_size", 3),
    )
    bank_path = Path(config["results"]["checkpoints"]) / f"patchcore_{cat}_{size}.npy"
    model.load(str(bank_path), expect={"category": cat, "image_size": size,
                                       "backbone": pc_cfg["backbone"]})
    bank_t = model.bank_t

    extractor = PatchFeatureExtractor(
        model.backbone, pc_cfg.get("neighborhood_size", 3)).eval()

    # 2) 래퍼가 원래 구현과 같은 값을 내는지 먼저 확인
    transform = build_transform(size)
    test_paths = [str(p) for p in sorted((root / "test").rglob("*.png"))]
    sample_path = test_paths[0]
    sample = transform(Image.open(sample_path).convert("RGB")).unsqueeze(0)

    with torch.no_grad():
        ref_patches, _ = model._extract_features(sample)
        wrap_patches = torch.from_numpy(to_patches(extractor(sample).numpy()))
    wrap_diff = float((ref_patches.cpu() - wrap_patches).abs().max())
    logger.info(f"래퍼 vs 원래 구현 최대 절대 오차: {wrap_diff:.3e}")
    if wrap_diff > 1e-4:
        logger.error("래퍼가 원래 구현과 다릅니다. 여기서 중단하는 것이 맞습니다.")
        return

    # 3) 내보내기
    onnx_path = ONNX_DIR / f"patchcore_features_{size}.onnx"
    export_onnx(extractor, size, onnx_path)

    so = ort.SessionOptions()
    if args.threads:
        so.intra_op_num_threads = args.threads
        torch.set_num_threads(args.threads)
    sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])

    # 4) 수치 일치
    num = numeric_check(extractor, sess, sample)
    logger.info(f"ONNX 수치 차이: 최대 {num['max_abs_diff']:.3e} "
                f"(특징 크기 대비 {num['relative_max']:.2e})")

    # 5) 단계별 지연
    torch_feat = lambda t: extractor(t).detach().numpy()
    onnx_feat  = lambda t: sess.run(None, {"image": t.numpy()})[0]

    def pre_fn(path):
        return transform(Image.open(path).convert("RGB")).unsqueeze(0)

    def dist_fn(feat_np):
        q = torch.from_numpy(to_patches(feat_np).astype(np.float32))
        d = torch.cdist(q, bank_t).min(dim=1).values
        return float(d.max())

    # 전처리는 파일 I/O를 포함하므로 저장 위치에 좌우된다.
    # Docker Desktop(Windows)의 바인드 마운트는 9p/virtiofs를 거쳐 매우 느리다.
    # 마운트 경로와 컨테이너 로컬 경로를 따로 재서 측정 환경의 영향을 분리한다.
    tmpdir = tempfile.mkdtemp()
    local_sample_path = os.path.join(tmpdir, Path(sample_path).name)
    shutil.copy(sample_path, local_sample_path)

    logger.info("단계별 지연 측정...")
    lat_pre_mount = measure_latency(pre_fn, sample_path, n_runs=args.runs)
    lat_pre_local = measure_latency(pre_fn, local_sample_path, n_runs=args.runs)
    lat_pre = lat_pre_local          # 합계에는 I/O 영향이 적은 쪽을 쓴다

    with torch.no_grad():
        lat_torch = measure_latency(torch_feat, sample, n_runs=args.runs)
    lat_onnx = measure_latency(onnx_feat, sample, n_runs=args.runs)

    feat_np = onnx_feat(sample)
    lat_dist = measure_latency(dist_fn, feat_np, n_runs=args.runs)

    total_torch = lat_pre["p50_ms"] + lat_torch["p50_ms"] + lat_dist["p50_ms"]
    total_onnx  = lat_pre["p50_ms"] + lat_onnx["p50_ms"]  + lat_dist["p50_ms"]

    # 6) AUROC
    res_auroc = {}
    if not args.skip_auroc:
        logger.info(f"AUROC 비교 ({len(test_paths)}장 x 2회)...")
        with torch.no_grad():
            s_t, labels = auroc_with(torch_feat, test_paths, transform, bank_t)
        s_o, _ = auroc_with(onnx_feat, test_paths, transform, bank_t)
        res_auroc = {
            "pytorch": float(roc_auc_score(labels, s_t)),
            "onnx"   : float(roc_auc_score(labels, s_o)),
            "max_score_diff": float(np.abs(s_t - s_o).max()),
        }

    # 7) 리포트
    torch_mb = sum(p.numel() * p.element_size()
                   for p in extractor.parameters()) / 1024**2
    onnx_mb  = onnx_path.stat().st_size / 1024**2
    bank_mb  = bank_t.numel() * 4 / 1024**2

    print(f"\n{'=' * 70}")
    print(f"PatchCore ONNX 변환 | {cat} | 입력 {size}x{size} | CPU"
          f"{f' | {args.threads} threads' if args.threads else ''}")
    print(f"{'=' * 70}")

    print(f"\n[수치 일치]  변환 대상: 특징 추출기")
    print(f"  최대 절대 오차 {num['max_abs_diff']:.3e} | "
          f"특징 평균 크기 {num['feature_scale']:.3f} | "
          f"상대 오차 {num['relative_max']:.2e}")

    print(f"\n[전처리 - 파일 위치에 따른 차이]")
    print(f"  바인드 마운트 (/app)  {lat_pre_mount['p50_ms']:>8.1f} ms")
    print(f"  컨테이너 로컬 (/tmp)  {lat_pre_local['p50_ms']:>8.1f} ms"
          f"   <- 합계에 사용")
    ratio = lat_pre_mount["p50_ms"] / max(lat_pre_local["p50_ms"], 1e-9)
    print(f"  마운트가 {ratio:.1f}배 느림"
          + ("  (측정 환경 영향이 큼)" if ratio > 1.5 else "  (차이 없음)"))

    print(f"\n[단계별 지연 - 이미지 1장, {args.runs}회, p50 기준]")
    print(f"  {'단계':<16}{'PyTorch':>12}{'ONNX':>12}{'변환':>8}")
    print("  " + "-" * 48)
    print(f"  {'1 전처리':<16}{lat_pre['p50_ms']:>11.1f}ms{lat_pre['p50_ms']:>11.1f}ms"
          f"{'공통':>8}")
    print(f"  {'2 특징 추출':<15}{lat_torch['p50_ms']:>11.1f}ms{lat_onnx['p50_ms']:>11.1f}ms"
          f"{'대상':>8}")
    print(f"  {'3 거리 계산':<15}{lat_dist['p50_ms']:>11.1f}ms{lat_dist['p50_ms']:>11.1f}ms"
          f"{'공통':>8}")
    print("  " + "-" * 48)
    print(f"  {'합계':<16}{total_torch:>11.1f}ms{total_onnx:>11.1f}ms")

    share = lat_torch["p50_ms"] / total_torch
    print(f"\n  특징 추출기 단독   {lat_torch['p50_ms'] / lat_onnx['p50_ms']:.2f}배")
    print(f"  추론 전체         {total_torch / total_onnx:.2f}배"
          f"   (특징 추출이 전체의 {share:.0%})")
    print(f"  꼬리 변동폭 p95-p50: PyTorch {lat_torch['p95_ms'] - lat_torch['p50_ms']:.1f}ms"
          f" -> ONNX {lat_onnx['p95_ms'] - lat_onnx['p50_ms']:.1f}ms")

    if res_auroc:
        print(f"\n[image AUROC]")
        print(f"  PyTorch {res_auroc['pytorch']:.6f} | ONNX {res_auroc['onnx']:.6f}"
              f" | 차이 {res_auroc['onnx'] - res_auroc['pytorch']:+.6f}"
              f" | 점수 최대 차이 {res_auroc['max_score_diff']:.3e}")

    print(f"\n[크기]")
    print(f"  PyTorch 파라미터 {torch_mb:.1f} MB | ONNX 파일 {onnx_mb:.1f} MB")
    print(f"  Memory Bank {bank_mb:.1f} MB ({bank_t.shape[0]}개 x {bank_t.shape[1]}d)"
          f" -- 변환 대상이 아니므로 그대로")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    prev = json.loads(OUT_PATH.read_text(encoding="utf-8")) if OUT_PATH.exists() else {}
    prev[cat] = {
        "opset": OPSET, "image_size": size, "threads": args.threads,
        "wrapper_max_diff": wrap_diff, "numeric": num,
        "latency": {"preprocess_mount": lat_pre_mount,
                    "preprocess_local": lat_pre_local,
                    "preprocess": lat_pre, "features_pytorch": lat_torch,
                    "features_onnx": lat_onnx, "distance": lat_dist,
                    "total_pytorch_p50_ms": total_torch,
                    "total_onnx_p50_ms": total_onnx,
                    "speedup_component": lat_torch["p50_ms"] / lat_onnx["p50_ms"],
                    "speedup_system": total_torch / total_onnx,
                    "feature_share": share},
        "auroc": res_auroc,
        "size_mb": {"pytorch_params": torch_mb, "onnx_file": onnx_mb,
                    "memory_bank": bank_mb},
    }
    OUT_PATH.write_text(json.dumps(prev, indent=2), encoding="utf-8")
    print(f"\n저장: {OUT_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", default="carpet")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--skip-auroc", action="store_true")
    main(parser.parse_args())