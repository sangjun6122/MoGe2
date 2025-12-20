# MoGe-2 테스트 결과

## 1. 테스트 환경

| 항목 | 사양 |
|------|------|
| 테스트 일자 | 2025-12-20 |
| OS | Linux (WSL2) |
| GPU | NVIDIA RTX 6000 Ada (48GB) |
| Python | 3.12.3 |
| PyTorch | 2.5.1+cu121 |
| CUDA | 12.1 |
| 모델 | Ruicheng/moge-2-vitl-normal (331M params) |

## 2. 테스트 목적

- MoGe-2 모델의 로컬 환경 동작 검증
- 단안 이미지 → 3D 깊이/노말 맵 변환 성능 확인
- 실내/실외 다양한 환경에서의 Metric Scale 정확도 검증

## 3. 테스트 과정

```
1) 저장소 클론 및 환경 설정
2) 모델 다운로드 (HuggingFace, ~1.3GB)
3) 직접 촬영한 이미지 3장 입력
4) 추론 실행 (depth, normal, mask, 3D mesh)
5) 결과 저장 (PNG, GLB 파일)
```

## 4. 입력 데이터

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

## 5. 출력 결과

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

## 6. 설치 및 테스트 방법

### 사전 요구사항

- **Python**: 3.8 이상
- **GPU**: NVIDIA GPU (CUDA 지원, 최소 6GB VRAM 권장)
- **Git**: 설치 필요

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

---

## 7. 모델 출력 설명

| 출력 | 형식 | 설명 |
|------|------|------|
| `points` | (H, W, 3) | 3D 포인트 맵 (미터 단위, Metric Scale) |
| `depth` | (H, W) | 깊이 맵 (미터 단위) |
| `normal` | (H, W, 3) | 노말 맵 (OpenCV 좌표계) |
| `mask` | (H, W) | 유효 픽셀 마스크 |
| `intrinsics` | (3, 3) | 카메라 내부 파라미터 |

## 8. 참고 자료

- [MoGe GitHub](https://github.com/microsoft/MoGe)
- [MoGe-2 프로젝트 페이지](https://wangrc.site/MoGe2Page/)
- [Hugging Face 데모](https://huggingface.co/spaces/Ruicheng/MoGe-2)
- [논문 (arXiv)](https://arxiv.org/abs/2507.02546)

---
*테스트 일시: 2025-12-20*
