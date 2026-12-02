# PRP — 제조 공정 이상 탐지 파이프라인

정상 제품 이미지만 학습해 불량을 찾아내고, 결과를 실시간으로 처리·저장·조회하는 시스템입니다.

| | |
|---|---|
| **탐지 성능** | MVTec AD 15개 카테고리 전수, image AUROC **0.980** (원 논문 0.990) |
| **처리 속도** | 이미지 1장 **165 ms** (CPU, ONNX 변환 후 / 변환 전 191 ms) |
| **파이프라인** | Kafka → 추론 → PostgreSQL → FastAPI, Docker Compose로 전 구간 동작 확인 |
| **개발 환경** | GPU 없이 노트북 CPU만 사용 (Intel Core Ultra 7 258V) |

공장 검사 라인에는 정상 제품만 쌓이고 불량은 드뭅니다. 게다가 어떤 형태의 불량이 나올지
미리 알 수 없어서 지도학습으로 풀기 어렵습니다. 그래서 **정상 데이터만으로 학습하고
정상에서 벗어난 정도로 판정**하는 이상 탐지 방식을 썼습니다.

---

## 아키텍처

```
[이미지 폴더]
      ↓
[Kafka Producer]  파일 경로만 전송 (이미지는 공유 볼륨)
      ↓
[Kafka Topic: anomaly-detection]
      ↓
[Consumer]  PatchCore 추론 → 히트맵 생성
      ↓                              ↘ 처리 실패
[PostgreSQL] ← → [FastAPI]        [DLQ: anomaly-detection-dlq]
```

이미지를 Kafka에 직접 넣지 않고 경로만 보냅니다. 메시지 크기 제한(기본 1 MB)에 걸리고
처리도 느려지기 때문입니다. 추론이 성공한 뒤에만 offset을 commit하고, 실패한 메시지는
DLQ로 보낸 뒤 commit해서 **유실도 무한 재처리도 일어나지 않게** 했습니다.

---

## 결과

### 모델

| 모델 | image AUROC (carpet) | 비고 |
|---|---|---|
| CNN AutoEncoder | 0.323 | 무작위(0.5)보다 낮음 — 원인은 아래에 |
| **PatchCore** | **0.989** | 15개 카테고리 평균 0.980 |

<details>
<summary>카테고리별 전체 결과 (클릭)</summary>

| category | image AUROC | pixel AUROC |
|---|---|---|
| bottle | 1.000 | 0.986 |
| cable | 0.994 | 0.986 |
| capsule | 0.990 | 0.989 |
| carpet | 0.989 | 0.990 |
| grid | 0.974 | 0.975 |
| hazelnut | 1.000 | 0.987 |
| leather | 1.000 | 0.993 |
| metal_nut | 0.997 | 0.984 |
| pill | 0.955 | 0.974 |
| screw | 0.927 | 0.976 |
| tile | 1.000 | 0.958 |
| toothbrush | 0.922 | 0.989 |
| transistor | 0.996 | 0.960 |
| wood | 0.986 | 0.942 |
| zipper | 0.975 | 0.986 |
| **평균** | **0.980** | **0.978** |

원 논문(PatchCore-1%) 평균은 image 0.990 / pixel 0.981입니다.
차이는 toothbrush와 screw 두 카테고리에서 나오며, 나머지 13개 평균은 0.989로 논문 수준입니다.

</details>

### 속도

이미지 1장 추론을 세 단계로 나눠 측정했습니다 (Docker/WSL2, CPU 4 스레드).

| 단계 | PyTorch | ONNX | ONNX 변환 대상 |
|---|---|---|---|
| 전처리 | 64.5 ms | 64.5 ms | 아니오 |
| 특징 추출 | 96.7 ms | 70.2 ms | **예** |
| 거리 계산 | 29.9 ms | 29.9 ms | 아니오 |
| **합계** | **191.1 ms** | **164.6 ms** | |

특징 추출기만 **1.38배** 빨라지지만, 전체에서 차지하는 비중이 51%라
**추론 전체로는 1.16배**입니다. 변환 전후 AUROC는 소수점 6자리까지 동일합니다.

---

## 어떻게 검증했나

숫자를 만드는 것보다, 그 숫자를 믿어도 되는지 확인하는 데 시간을 더 썼습니다.

- **재현** — 3개월 뒤 다른 라이브러리 버전에서 다시 돌려 소수점 끝자리까지 일치
- **신뢰구간** — AUROC 0.980의 95% 구간은 [0.971, 0.988]. 논문과의 차이가 표본 오차인지 확인
- **데이터 누수 제거** — 임계값이 테스트셋에 맞춰져 있던 것을 발견해 학습 데이터 기준으로 교체
- **가설 3건 기각** — 세운 가설 중 셋은 실험으로 틀렸음을 확인하고 그대로 기록
- **AutoEncoder 실패 원인 규명** — 왜 안 됐는지를 추측이 아니라 측정으로 설명
- **측정 환경 점검** — 같은 코드가 환경에 따라 다른 결론을 내는 경우를 찾아 분리

→ 자세한 내용: **[docs/검증.md](docs/검증.md)**

---

## 기술 스택

| 분류 | 기술 |
|---|---|
| 데이터 | MVTec AD |
| 모델 | CNN AutoEncoder → PatchCore (Wide ResNet50-2) |
| 평가 | scikit-learn, SciPy, 부트스트랩 |
| 배포 최적화 | ONNX, ONNX Runtime |
| 파이프라인 | Kafka (수동 commit + DLQ) |
| 서빙 | FastAPI |
| 저장 | PostgreSQL |
| 시각화 | OpenCV (Anomaly Map) |
| 배포 | Docker Compose |

---

## 시작하기

### 1. 데이터

[MVTec AD 공식 페이지](https://www.mvtec.com/company/research/datasets/mvtec-ad)에서 내려받아
`data/mvtec/`에 둡니다.

### 2. Memory Bank 구축 및 평가

```bash
export PYTHONPATH=.          # Windows: set PYTHONPATH=.

python models/patchcore/train.py --category carpet
python evaluate.py --category carpet
```

`evaluate.py`가 지표와 운영 임계값을 `results/metrics/{category}.json`에 기록하고,
추론 시 그 값을 읽습니다. 따라서 **train → evaluate 순서**로 실행해야 합니다.

전체 15개 카테고리:

```bash
for c in bottle cable capsule carpet grid hazelnut leather metal_nut \
         pill screw tile toothbrush transistor wood zipper; do
  python models/patchcore/train.py --category $c
done
python evaluate.py --all
```

### 3. 파이프라인

```bash
docker compose up -d --build
docker compose run producer
```

| 서비스 | 주소 |
|---|---|
| FastAPI Swagger | http://localhost:8000/docs |
| Health Check | http://localhost:8000/health |

---

## 프로젝트 구조

```
prp/
├── models/
│   ├── autoencoder/        베이스라인
│   └── patchcore/          본 모델 (특징 추출 + coreset + Memory Bank)
├── pipeline/               Kafka producer / consumer
├── api/                    FastAPI
├── db/                     PostgreSQL 모델·세션
├── verification/           검증·실험 스크립트 (아래 참조)
├── docs/검증.md            검증 과정 상세
├── evaluate.py             정량 평가, 운영 임계값 산출
└── docker-compose.yml
```

`verification/`의 스크립트는 모두 **프로젝트 루트에서** 실행합니다.

| 스크립트 | 묻는 것 |
|---|---|
| `bootstrap_ci.py` | AUROC 0.980은 얼마나 믿을 값인가 |
| `threshold_sweep.py` | 운영 임계값의 기준에 근거가 있나 |
| `calibration_split.py` | 임계값 오차는 분포 차이인가 표본 부족인가 |
| `ablation_bank_size.py` | Memory Bank 크기가 성능을 좌우하나 |
| `ablation_aggregation.py` | 패치 점수를 모으는 방식을 바꾸면 나아지나 |
| `ae_bottleneck.py` | AutoEncoder 실패가 구조 때문인가 |
| `ae_failure_cause.py` | 그러면 진짜 원인은 무엇인가 |
| `onnx_benchmark.py` | ONNX 변환이 정확도와 속도를 어떻게 바꾸나 |

---

## 주요 설계 결정

**왜 Kafka에 이미지를 직접 넣지 않았나**
메시지 크기 제한(기본 1 MB)에 걸리고 처리가 느려집니다. 이미지는 공유 볼륨에 두고
경로만 전송합니다. 프로덕션에서는 S3/MinIO URL로 바꾸는 것이 자연스럽습니다.

**왜 offset을 수동 commit하고 DLQ를 두나**
실패한 메시지를 그냥 commit하면 유실되고, commit하지 않으면 같은 메시지를 무한히
재처리(poison message)하게 됩니다. DLQ로 옮긴 뒤 commit해서 양쪽을 피합니다.
DLQ 전송 자체가 실패하면 commit하지 않으므로 메시지가 보존됩니다.

**왜 Memory Bank에 메타데이터를 함께 저장하나**
Memory Bank는 backbone, layer 조합, 입력 해상도, 카테고리에 따라 전혀 다른 객체입니다.
배열만 저장하면 설정을 바꾸고 재학습하지 않았을 때 차원이 우연히 맞는 한
**에러 없이 잘못된 결과**가 나옵니다. 저장 시 메타데이터를 기록하고 로드 시 대조해
불일치하면 즉시 중단합니다.

**왜 임계값을 설정 파일에 적어두지 않나**
처음에는 `threshold: 4.5`를 설정에 두었는데, 이 값은 테스트셋 정상 이미지의 최댓값에
맞춰 고른 것이라 테스트 데이터 누수였습니다. 지금은 학습용 정상 이미지의 20% holdout에서
산출해 지표 파일에 기록하고, 추론 시 그 값을 읽습니다.

---

## 한계와 향후 과제

- **데이터셋이 하나입니다.** MVTec AD로만 측정했고, 실제 공장 이미지에서도 같은 성능이
  나온다는 근거는 없습니다.
- **오탐 1% 목표는 이 데이터셋에서 검증할 수 없습니다.** 보정 표본이 97장 이상 필요한데
  MVTec의 카테고리당 정상 테스트 이미지는 평균 32장입니다. ([상세](docs/검증.md))
- **screw(0.927), toothbrush(0.922)가 논문 수준에 못 미칩니다.** 원인을 일부 규명했지만
  (정상 이미지의 이상치 패치) 해결은 하지 못했습니다.
- **pixel AUROC는 낙관적입니다.** 결함 픽셀이 전체의 1% 미만이라 클래스 불균형이 심합니다.
  더 엄밀한 비교에는 AUPRO가 적절합니다.
- **INT8 양자화 미수행.** 특징 추출이 전체 지연의 51%이므로 추가 개선 여지가 있습니다.
- 이미지 저장소를 공유 볼륨에서 S3/MinIO로 전환