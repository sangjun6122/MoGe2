# MoGe-2 모델 테스트 결과

## 테스트 환경

| 항목 | 세부 정보 |
|------|----------|
| OS | Linux 6.6.87.2 (WSL2) |
| GPU | NVIDIA RTX 6000 Ada Generation (48GB) |
| Python | 3.12.3 |
| PyTorch | 2.5.1+cu121 |
| 모델 | MoGe-2 (moge-2-vitl-normal, 331M params) |
| 정밀도 | FP32 (테스트), FP16 (GLB 생성) |

## 테스트 목적

- MoGe-2 모델의 단안 깊이 추정 성능 검증
- 다양한 해상도의 이미지에 대한 추론 시간 측정
- 출력물(depth map, normal map, point cloud, 3D mesh) 품질 확인

## 테스트 과정

1. 모델 로드 (Hugging Face Hub에서 다운로드)
2. GPU 워밍업 (첫 추론)
3. 테스트 이미지 3장에 대해 추론 실행
4. 각 이미지별 추론 시간 측정 (CUDA synchronize 후)
5. 결과물 저장 (depth, normal, mask, point cloud, GLB mesh)

## 추론 성능

| 지표 | 값 |
|------|-----|
| 모델 로딩 시간 | 116.44초 (첫 다운로드 포함) |
| 평균 추론 시간 | **64.6ms** |
| 최소 추론 시간 | 57.4ms |
| 최대 추론 시간 | 77.4ms |

## 입력 데이터

### 1. 실내 (HouseIndoor)
![Input - HouseIndoor](input_samples/01_HouseIndoor.jpg)
- 해상도: 1500 x 1000
- 추론 시간: 57.4ms
- 깊이 범위: 0.86m ~ 4.47m (metric scale)

### 2. 근접 촬영 (BunnyCake)
![Input - BunnyCake](input_samples/04_BunnyCake.jpg)
- 해상도: 547 x 800
- 추론 시간: 77.4ms
- 깊이 범위: 1.38m ~ 2.55m (metric scale)

### 3. 야외 풍경 (Mountain)
![Input - Mountain](input_samples/05_Mountain.jpg)
- 해상도: 2048 x 1015
- 추론 시간: 58.8ms
- 깊이 범위: 13.67m ~ ∞ (원거리)

## 출력 결과

### 결과물 구조
```
output/
├── 01_HouseIndoor/
│   ├── input.png      # 원본 이미지
│   ├── depth.png      # 깊이 맵 (컬러맵 적용)
│   ├── normal.png     # 노말 맵
│   ├── mask.png       # 유효 영역 마스크
│   ├── pointcloud.ply # 포인트 클라우드
│   └── mesh.glb       # 3D 메시 (텍스처 포함)
├── 04_BunnyCake/
│   └── ...
└── 05_Mountain/
    └── ...
```

### 출력 샘플 (01_HouseIndoor)

| Depth Map | Normal Map |
|-----------|------------|
| ![Depth](output/01_HouseIndoor/depth.png) | ![Normal](output/01_HouseIndoor/normal.png) |

## 설치 및 재현 방법

### Step 1: 저장소 클론
```bash
git clone https://github.com/microsoft/MoGe.git
cd MoGe
```

### Step 2: 가상환경 생성 및 활성화
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: 의존성 설치
```bash
pip install -r requirements.txt
```

### Step 4: 추론 테스트 실행
```bash
# 기본 추론 (maps, glb, ply 모두 저장)
python moge/scripts/infer.py -i example_images/ -o output/ --maps --glb --ply --fp16

# 단일 이미지 추론
python moge/scripts/infer.py -i example_images/01_HouseIndoor.jpg -o output/ --maps --glb --fp16
```

### Step 5: Gradio 웹 데모 실행 (선택)
```bash
python moge/scripts/app.py --share
```

### Step 6: 커스텀 테스트 스크립트 실행
```bash
python test_results/run_inference_test.py
```

## 모델 출력 설명

| 출력 | 형식 | 설명 |
|------|------|------|
| `points` | (H, W, 3) | OpenCV 좌표계 포인트 맵 (metric scale) |
| `depth` | (H, W) | 깊이 맵 (미터 단위) |
| `normal` | (H, W, 3) | 노말 맵 (OpenCV 좌표계) |
| `mask` | (H, W) | 유효 픽셀 마스크 |
| `intrinsics` | (3, 3) | 정규화된 카메라 내부 파라미터 |

## 참고 자료

- [MoGe GitHub](https://github.com/microsoft/MoGe)
- [MoGe-2 프로젝트 페이지](https://wangrc.site/MoGe2Page/)
- [Hugging Face 데모](https://huggingface.co/spaces/Ruicheng/MoGe-2)
- [논문 (arXiv)](https://arxiv.org/abs/2507.02546)

## 3D 결과물 뷰어

생성된 GLB 파일은 아래 방법으로 확인 가능:
- [GitHub Pages 3D Viewer](../docs/index.html) (본 저장소)
- [three.js Editor](https://threejs.org/editor/)
- [Sketchfab](https://sketchfab.com/)
- Blender, MeshLab 등 3D 소프트웨어

---
*테스트 일시: 2024-12-20*
