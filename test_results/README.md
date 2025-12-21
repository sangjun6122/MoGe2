# MoGe-2 테스트 결과

> MoGe-2: Accurate Monocular Geometry with Metric Scale and Sharp Details

**Author**: Sangjun Jang
**Affiliation**: Sungkyunkwan University, Department of Smart Factory Convergence
**Test Date**: 2025-12-20

---

## 프로젝트 배경

### MoGe란?

MoGe(Monocular Geometry Estimation)는 **단일 이미지에서 3D 기하 정보를 추출**하는 Microsoft Research의 최신 모델입니다.

### 왜 MoGe-2인가?

| 항목 | 기존 Depth Estimation | MoGe-2 |
|------|----------------------|--------|
| 출력 | 상대적 깊이 (Relative) | **절대 깊이 (Metric, 미터 단위)** |
| Normal Map | 깊이에서 계산 (노이즈 많음) | **별도 헤드로 직접 예측 (선명)** |
| 카메라 정보 | 필요 | **자동 추정** |
| 실용성 | 시각화용 | **실제 3D 측정 가능** |

### 테스트 목적

- MoGe-2 모델의 로컬 환경 동작 검증
- 단안 이미지 → 3D 깊이/노말 맵 변환 성능 확인
- 실내/실외 다양한 환경에서의 Metric Scale 정확도 검증
- 3D 착시 벽화(Anamorphic Art)에 대한 모델 반응 테스트

---

## 테스트 환경

| 항목 | 사양 |
|------|------|
| 테스트 일자 | 2025-12-20 |
| OS | Linux (WSL2) 6.6.87.2-microsoft-standard-WSL2 |
| GPU | NVIDIA RTX 6000 Ada (48GB) |
| Python | 3.12.3 |
| PyTorch | 2.5.1+cu121 |
| CUDA | 12.1 |
| 모델 | Ruicheng/moge-2-vitl-normal (331M params) |

---

## 입력 데이터

- **이미지 수**: 3장
- **촬영 환경**: 실외 운동장, 실내 수족관, 실내 공장

<p float="left">
  <img src="custom_input/01_outdoor_field.jpg" width="250" />
  <img src="custom_input/02_indoor_aquarium.jpg" width="250" />
  <img src="custom_input/03_indoor_factory.jpg" width="250" />
</p>

| 이미지 | 설명 | 원본 해상도 |
|--------|------|-------------|
| 01_outdoor_field | 야외 운동장 (원거리) | 4032 x 3024 |
| 02_indoor_aquarium | 수족관 내부 (중거리) | 4032 x 3024 |
| 03_indoor_factory | 공장 내부 (근거리~중거리) | 5712 x 4284 |

---

## 출력 결과

### 추론 성능

| 항목 | 값 |
|------|-----|
| 모델 로딩 시간 | 6.38초 |
| 평균 추론 시간 | **60.4ms** |
| 최소 추론 시간 | 58.8ms |
| 최대 추론 시간 | 61.4ms |

### 이미지별 결과

#### 1. 야외 운동장 (01_outdoor_field)

| 입력 | Depth Map | Normal Map |
|------|-----------|------------|
| ![Input](custom_output/01_outdoor_field/input.png) | ![Depth](custom_output/01_outdoor_field/depth.png) | ![Normal](custom_output/01_outdoor_field/normal.png) |

- **처리 해상도**: 1536 x 1152
- **추론 시간**: 61.1ms
- **깊이 범위**: 2.63m ~ 100.69m (Metric Scale)

#### 2. 수족관 (02_indoor_aquarium)

| 입력 | Depth Map | Normal Map |
|------|-----------|------------|
| ![Input](custom_output/02_indoor_aquarium/input.png) | ![Depth](custom_output/02_indoor_aquarium/depth.png) | ![Normal](custom_output/02_indoor_aquarium/normal.png) |

- **처리 해상도**: 1536 x 1152
- **추론 시간**: 61.4ms
- **깊이 범위**: 2.09m ~ 51.38m (Metric Scale)

#### 3. 공장 내부 (03_indoor_factory)

| 입력 | Depth Map | Normal Map |
|------|-----------|------------|
| ![Input](custom_output/03_indoor_factory/input.png) | ![Depth](custom_output/03_indoor_factory/depth.png) | ![Normal](custom_output/03_indoor_factory/normal.png) |

- **처리 해상도**: 1536 x 1152
- **추론 시간**: 58.8ms
- **깊이 범위**: 1.88m ~ 16.91m (Metric Scale)

### 3D 착시 벽화 (Anamorphic Street Art)

MoGe가 3D 착시 벽화를 어떻게 인식하는지 테스트. 모델이 착시 아트의 의도대로 "속아서" 실제 3D로 인식함.

#### 4. 새 벽화 (04_mural_bird)

| 입력 | Depth Map | Normal Map |
|------|-----------|------------|
| ![Input](custom_input/04_mural_bird.jpg) | ![Depth](custom_output/04_mural_bird/depth.png) | ![Normal](custom_output/04_mural_bird/normal.png) |

- **추론 시간**: 69.3ms
- **깊이 범위**: 2.40m ~ 9.99m
- **관찰**: 새가 벽에서 튀어나온 것처럼 깊이 추정

#### 5. 하이에나 벽화 (05_mural_hyena)

| 입력 | Depth Map | Normal Map |
|------|-----------|------------|
| ![Input](custom_input/05_mural_hyena.jpg) | ![Depth](custom_output/05_mural_hyena/depth.png) | ![Normal](custom_output/05_mural_hyena/normal.png) |

- **추론 시간**: 82.7ms
- **깊이 범위**: 2.04m ~ 6.00m
- **관찰**: 사람(가까움)과 하이에나(중간 거리)를 구분

#### 6. 개구리 벽화 (06_mural_frog)

| 입력 | Depth Map | Normal Map |
|------|-----------|------------|
| ![Input](custom_input/06_mural_frog.jpg) | ![Depth](custom_output/06_mural_frog/depth.png) | ![Normal](custom_output/06_mural_frog/normal.png) |

- **추론 시간**: 64.1ms
- **깊이 범위**: 1.98m ~ 10.44m
- **관찰**: 개구리가 벽에서 돌출된 것처럼 인식

출처: 멕시코 출신 오데이의 3차원 입체 벽화 그래비티 그림

---

## 재현 가이드 (Reproduction Guide)

### 시스템 요구사항

| 항목 | 최소 사양 | 권장 사양 |
|------|-----------|-----------|
| GPU | NVIDIA GPU (6GB+ VRAM) | RTX 3080 / RTX 4080 이상 |
| CUDA | 11.8 이상 | 12.1 |
| Python | 3.8 이상 | 3.10~3.12 |
| RAM | 8GB | 16GB 이상 |
| 저장 공간 | 5GB (모델 + 의존성) | 10GB |

### 사전 준비

```bash
# CUDA 버전 확인
nvcc --version
nvidia-smi

# Python 버전 확인
python --version
```

### Step 1: 저장소 클론

```bash
git clone https://github.com/microsoft/MoGe.git
cd MoGe
```

### Step 2: 가상환경 생성

```bash
# 가상환경 생성
python -m venv venv

# 가상환경 활성화
# Linux/Mac:
source venv/bin/activate
# Windows:
venv\Scripts\activate
```

### Step 3: 의존성 설치

```bash
pip install -r requirements.txt
```

### Step 4: 기본 테스트 실행

```bash
# 예제 이미지로 추론 (maps, glb, ply 모두 저장)
python moge/scripts/infer.py -i example_images/ -o output/ --maps --glb --ply --fp16
```

**예상 출력:**
```
Inference: 100%|██████████| 10/10 [00:15<00:00,  1.50s/it]
```

> **참고**: 첫 실행 시 모델(약 1.3GB)이 자동으로 다운로드됩니다.

### Step 5: 웹 데모 실행 (선택사항)

```bash
# Gradio 데모 실행
python moge/scripts/app.py --share
```

브라우저에서 http://localhost:7860 접속하여 이미지를 업로드하고 3D 재구성 결과를 확인할 수 있습니다.

### Step 6: 자신의 이미지로 테스트하기

```bash
# 단일 이미지 추론
python moge/scripts/infer.py -i YOUR_IMAGE.jpg -o output/ --maps --glb --fp16

# 폴더 내 모든 이미지 추론
python moge/scripts/infer.py -i YOUR_FOLDER/ -o output/ --maps --glb --fp16
```

### 출력 파일 구조

```
output/
├── YOUR_IMAGE/
│   ├── image.png       # 입력 이미지
│   ├── depth.png       # 깊이 맵 (컬러)
│   ├── normal.png      # 노말 맵
│   ├── mask.png        # 유효 영역 마스크
│   └── mesh.glb        # 3D 메시 (텍스처 포함)
```

### 주의사항 및 트러블슈팅

#### CUDA Out of Memory (OOM)
```bash
# 해결 방법 1: FP16 사용 (기본 권장)
python moge/scripts/infer.py -i image.jpg -o output/ --fp16

# 해결 방법 2: 해상도 낮추기 (--resolution-level)
python moge/scripts/infer.py -i image.jpg -o output/ --resolution-level 7

# 해결 방법 3: CPU 사용 (느림)
python moge/scripts/infer.py -i image.jpg -o output/ --device cpu
```

#### PyTorch/CUDA 버전 불일치
```bash
# CUDA 12.1 기준 설치
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# CUDA 11.8 기준 설치
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

#### Gradio 웹 데모 접속 불가
```bash
# 외부 접속 허용 (--share 옵션)
python moge/scripts/app.py --share

# 특정 포트 지정
python moge/scripts/app.py --server-port 7861
```

#### Windows 환경
```bash
# Git Bash 또는 WSL2 권장
# PowerShell에서 실행 시 경로 문제 주의
python moge\scripts\infer.py -i image.jpg -o output\ --maps --fp16
```

### 예상 추론 시간

| GPU | 해상도 | FP16 | 추론 시간 |
|-----|--------|------|-----------|
| RTX 4090 | 1536x1152 | Yes | ~40ms |
| RTX 3090 | 1536x1152 | Yes | ~60ms |
| RTX 6000 Ada | 1536x1152 | Yes | ~60ms |
| RTX 3080 | 1536x1152 | Yes | ~80ms |
| RTX 3060 | 1536x1152 | Yes | ~120ms |

---

## 모델 출력 설명

| 출력 | 형식 | 설명 |
|------|------|------|
| `points` | (H, W, 3) | 3D 포인트 맵 (미터 단위, Metric Scale) |
| `depth` | (H, W) | 깊이 맵 (미터 단위) |
| `normal` | (H, W, 3) | 노말 맵 (OpenCV 좌표계) |
| `mask` | (H, W) | 유효 픽셀 마스크 |
| `intrinsics` | (3, 3) | 카메라 내부 파라미터 |

---

## 파일 구조

```
test_results/
├── README.md                    # 본 문서 (테스트 결과)
├── CODE_REVIEW.md               # 코드 리뷰 문서
├── run_custom_test.py           # 커스텀 테스트 스크립트
├── run_inference_test.py        # 추론 테스트 스크립트
├── custom_input/                # 입력 이미지
│   ├── 01_outdoor_field.jpg
│   ├── 02_indoor_aquarium.jpg
│   ├── 03_indoor_factory.jpg
│   ├── 04_mural_bird.jpg
│   ├── 05_mural_hyena.jpg
│   └── 06_mural_frog.jpg
└── custom_output/               # 출력 결과
    ├── 01_outdoor_field/
    │   ├── input.png
    │   ├── depth.png
    │   ├── normal.png
    │   ├── mask.png
    │   └── mesh.glb
    ├── 02_indoor_aquarium/
    ├── 03_indoor_factory/
    ├── 04_mural_bird/
    ├── 05_mural_hyena/
    └── 06_mural_frog/
```

---

## 참고 자료

- [MoGe GitHub](https://github.com/microsoft/MoGe)
- [MoGe-2 프로젝트 페이지](https://wangrc.site/MoGe2Page/)
- [Hugging Face 데모](https://huggingface.co/spaces/Ruicheng/MoGe-2)
- [논문 (arXiv)](https://arxiv.org/abs/2507.02546)

---

## Citation

```bibtex
@article{wang2024moge,
  title={MoGe: Unlocking Accurate Monocular Geometry Estimation for Open-Domain Images with Optimal Training Supervision},
  author={Wang, Ruicheng and Xu, Sicheng and Dai, Cassie and Xiang, Jianfeng and Deng, Yu and Tong, Xin and Yang, Jiaolong},
  journal={arXiv preprint arXiv:2410.19115},
  year={2024}
}
```

---
*테스트 일시: 2025-12-20*
