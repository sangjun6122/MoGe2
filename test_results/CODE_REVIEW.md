# MoGe 코드 리뷰

## 1. 프로젝트 구조

```
MoGe/
├── moge/
│   ├── model/              # 핵심 모델
│   │   ├── v1.py           # MoGe-1 모델 클래스
│   │   ├── v2.py           # MoGe-2 모델 클래스
│   │   ├── modules.py      # 공통 모듈 (인코더, 헤드)
│   │   └── dinov2/         # DINOv2 백본
│   ├── train/              # 학습 관련
│   │   ├── losses.py       # 손실 함수
│   │   └── dataloader.py   # 데이터 로더
│   ├── utils/              # 유틸리티
│   │   ├── geometry_torch.py   # 기하 변환 (PyTorch)
│   │   ├── geometry_numpy.py   # 기하 변환 (NumPy)
│   │   ├── alignment.py        # 정렬 알고리즘
│   │   └── io.py               # 입출력 (GLB, PLY)
│   ├── scripts/            # 실행 스크립트
│   │   ├── infer.py        # 추론 스크립트
│   │   ├── app.py          # Gradio 웹 데모
│   │   └── train.py        # 학습 스크립트
│   └── test/               # 평가
│       └── metrics.py      # 평가 지표
└── configs/                # 학습 설정 파일
```

## 2. 모델 아키텍처

### 전체 파이프라인

```
입력 이미지 [B, 3, H, W]
        ↓
┌───────────────────────────────┐
│   DINOv2 Encoder (ViT-L/14)   │
│   - Patch Embedding (14x14)   │
│   - Transformer Blocks        │
│   - Multi-scale Features      │
└───────────────────────────────┘
        ↓
    Features [B, C, H/14, W/14] + CLS Token
        ↓
┌───────────────────────────────┐
│         Neck (ConvStack)      │
│   - UV 좌표 concat            │
│   - Residual Conv Blocks      │
│   - Progressive Upsampling    │
└───────────────────────────────┘
        ↓
    ┌────┴────┬────────┬──────────┐
    ↓         ↓        ↓          ↓
Points     Normal    Mask      Scale
 Head       Head     Head       Head
    ↓         ↓        ↓          ↓
Point Map  Normal   Binary     Metric
(H,W,3)    (H,W,3)  Mask(H,W)  Scale
```

### 핵심 컴포넌트

| 컴포넌트 | 역할 | 출력 형태 |
|---------|------|----------|
| **DINOv2Encoder** | 이미지 특성 추출 | `[B, C, H/14, W/14]` |
| **Neck (ConvStack)** | 다중 스케일 특성 융합 | `[B, C, H, W]` (5레벨) |
| **PointsHead** | 3D 포인트 맵 예측 | `[B, H, W, 3]` |
| **NormalHead** | 노말 맵 예측 (v2) | `[B, H, W, 3]` |
| **MaskHead** | 유효 영역 마스크 | `[B, H, W]` |
| **ScaleHead** | 메트릭 스케일 (v2) | `[B, 1]` |

## 3. 핵심 코드 분석

### 3.1 MoGe-2 메인 클래스

**파일**: `moge/model/v2.py:22-193`

```python
class MoGeModel(nn.Module):
    def __init__(self,
        encoder: Dict[str, Any],
        neck: Dict[str, Any],
        points_head: Dict[str, Any] = None,
        mask_head: Dict[str, Any] = None,
        normal_head: Dict[str, Any] = None,  # MoGe-2 신규
        scale_head: Dict[str, Any] = None,   # MoGe-2 신규
        remap_output: str = 'linear',
        num_tokens_range: List[int] = [1200, 3600],
    ):
        self.encoder = DINOv2Encoder(**encoder)
        self.neck = ConvStack(**neck)
        # 조건부 헤드 생성 (모듈화)
        if points_head is not None:
            self.points_head = ConvStack(**points_head)
        if normal_head is not None:
            self.normal_head = ConvStack(**normal_head)
        ...
```

**특징**:
- MoGe-1 대비 모듈화 개선 (헤드 분리)
- Normal 맵 + Metric Scale 추가
- 설정 파일 기반 구조 정의

### 3.2 Forward Pass

**파일**: `moge/model/v2.py:138-192`

```python
def forward(self, image: torch.Tensor, num_tokens: int):
    # 1. 백본 인코딩
    features, cls_token = self.encoder(image, base_h, base_w, return_class_token=True)

    # 2. UV 좌표 concat (aspect ratio awareness)
    for level in range(5):
        uv = normalized_view_plane_uv(width, height, aspect_ratio)
        features[level] = torch.concat([features[level], uv], dim=1)

    # 3. Neck으로 특성 융합
    features = self.neck(features)

    # 4. 각 헤드에서 예측
    points = self.points_head(features)[-1]
    normal = self.normal_head(features)[-1]
    mask = self.mask_head(features)[-1]
    metric_scale = self.scale_head(cls_token)

    # 5. 후처리 (remap, normalize, sigmoid)
    points = self._remap_points(points)  # sinh_exp 변환
    normal = F.normalize(normal, dim=-1)
    mask = mask.sigmoid()
    metric_scale = metric_scale.exp()

    return {'points': points, 'normal': normal, 'mask': mask, 'metric_scale': metric_scale}
```

### 3.3 DINOv2 인코더

**파일**: `moge/model/modules.py:71-136`

```python
class DINOv2Encoder(nn.Module):
    def __init__(self, backbone: str, intermediate_layers: List[int], dim_out: int):
        # DINOv2 백본 로드
        self.backbone = dinov2_vitl14(pretrained=False)

        # 다중 레이어 출력 프로젝션
        self.output_projections = nn.ModuleList([
            nn.Conv2d(dim_features, dim_out, kernel_size=1)
            for _ in range(num_features)
        ])

        # ImageNet 정규화
        self.register_buffer("image_mean", torch.tensor([0.485, 0.456, 0.406]))
        self.register_buffer("image_std", torch.tensor([0.229, 0.224, 0.225]))

    def forward(self, image, token_rows, token_cols):
        # 1. 이미지 리사이즈 (14의 배수)
        image_14 = F.interpolate(image, (token_rows * 14, token_cols * 14))

        # 2. 정규화
        image_14 = (image_14 - self.image_mean) / self.image_std

        # 3. 중간 레이어 추출 (다중 스케일)
        features = self.backbone.get_intermediate_layers(image_14, n=self.intermediate_layers)

        # 4. 프로젝션 및 합산
        x = torch.stack([proj(feat) for proj, feat in zip(self.output_projections, features)]).sum(dim=0)

        return x, cls_token
```

**핵심 메커니즘**:
- 14x14 패치 기반 ViT 구조
- 중간 레이어에서 다중 스케일 특성 추출
- CLS 토큰은 메트릭 스케일 예측에 사용

### 3.4 ConvStack (Neck & Heads)

**파일**: `moge/model/modules.py:195-254`

```python
class ConvStack(nn.Module):
    def __init__(self, dim_in, dim_res_blocks, dim_out, resamplers):
        # 입력 프로젝션
        self.input_blocks = nn.ModuleList([
            nn.Conv2d(dim_in, dim_res_block, kernel_size=1)
        ])

        # 업샘플러 (Pixel Shuffle)
        self.resamplers = nn.ModuleList([
            Resampler(dim_prev, dim_succ, scale_factor=2, type_='pixel_shuffle')
        ])

        # Residual Blocks
        self.res_blocks = nn.ModuleList([
            nn.Sequential(
                ResidualConvBlock(dim, dim, hidden_dim)
                for _ in range(num_res_blocks)
            )
        ])

    def forward(self, in_features: List[torch.Tensor]):
        for i in range(len(self.res_blocks)):
            x = self.input_blocks[i](in_features[i])  # Skip connection
            x = x + feature  # Feature fusion
            x = self.res_blocks[i](x)
            x = self.resamplers[i](x)  # 2x Upsample
        return out_features
```

**5-레벨 피라미드 구조**:
```
Level 0: H/14 × W/14 (ViT 출력)
Level 1: H/7  × W/7  (2x upsample)
Level 2: H/4  × W/4  (2x upsample)
Level 3: H/2  × W/2  (2x upsample)
Level 4: H    × W    (2x upsample, 최종 출력)
```

### 3.5 UV 좌표 활용 (Aspect Ratio Awareness)

**파일**: `moge/utils/geometry_torch.py:40-52`

```python
def normalized_view_plane_uv(width, height, aspect_ratio=None):
    """
    UV 좌표: 이미지 대각선 기준으로 정규화
    - 좌상단: (-w/diag, -h/diag)
    - 우하단: (+w/diag, +h/diag)
    """
    span_x = aspect_ratio / (1 + aspect_ratio ** 2) ** 0.5
    span_y = 1 / (1 + aspect_ratio ** 2) ** 0.5

    u = torch.linspace(-span_x, span_x, width)
    v = torch.linspace(-span_y, span_y, height)

    return torch.stack(torch.meshgrid(u, v), dim=-1)
```

**목적**: 다양한 종횡비 이미지 처리 시 일관된 기하 정보 제공

### 3.6 추론 파이프라인

**파일**: `moge/model/v2.py:194-303`

```python
@torch.inference_mode()
def infer(self, image, num_tokens=None, resolution_level=9, fov_x=None):
    # 1. Forward pass (FP16 혼합 정밀도)
    with torch.autocast(device_type='cuda', dtype=torch.float16):
        output = self.forward(image, num_tokens=num_tokens)

    # 2. 마스크 이진화
    mask_binary = mask > 0.5

    # 3. 카메라 내부 파라미터 복원
    if fov_x is None:
        # Point map에서 focal, shift 추정
        focal, shift = recover_focal_shift(points, mask_binary)
    else:
        # 알려진 FoV 사용
        focal = aspect_ratio / sqrt(1 + aspect_ratio²) / tan(fov_x/2)

    # 4. Intrinsics 행렬 생성
    intrinsics = intrinsics_from_focal_center(fx, fy, 0.5, 0.5)

    # 5. Depth 계산
    depth = points[..., 2] + shift

    # 6. (선택) Projection constraint 적용
    if force_projection:
        points = depth_map_to_point_map(depth, intrinsics)

    # 7. Metric scale 적용 (MoGe-2)
    if metric_scale is not None:
        points *= metric_scale
        depth *= metric_scale

    return {'points': points, 'depth': depth, 'intrinsics': intrinsics, 'mask': mask}
```

## 4. 손실 함수 (Training)

### 4.1 Affine Invariant Global Loss

**파일**: `moge/train/losses.py:30-69`

```python
def affine_invariant_global_loss(pred_points, gt_points, align_resolution=64):
    """
    전역 정렬 후 L1 손실 계산

    핵심 아이디어:
    - Scale + Z-shift로 예측/GT 정렬
    - 깊이 역수 가중치 적용 (가까운 물체 중요)
    """
    # 1. 저해상도로 다운샘플링 (효율성)
    pred_lr, gt_lr = masked_nearest_resize(pred, gt, size=(64, 64))

    # 2. Scale + Z-shift 최적화
    scale, shift = align_points_scale_z_shift(pred_lr, gt_lr, weight)

    # 3. 정렬 적용
    pred_aligned = scale * pred + shift

    # 4. 깊이 역수 가중 L1 손실
    weight = 1 / gt_points[..., 2]
    loss = (|pred_aligned - gt| * weight).mean()

    return loss
```

### 4.2 Affine Invariant Local Loss

**파일**: `moge/train/losses.py:112-206`

```python
def affine_invariant_local_loss(pred_points, gt_points, focal, level=16):
    """
    지역 패치 기반 정렬 손실

    핵심 아이디어:
    - 이미지를 다양한 스케일의 패치로 분할
    - 각 패치별 독립적 정렬 (세부 구조 보존)
    """
    # 1. 패치 앵커 샘플링 (중요도 기반)
    anchor_weights = compute_anchor_sampling_weight(gt_points, mask, radius_2d, radius_3d)
    anchors = torch.multinomial(anchor_weights, num_patches)

    # 2. 3D 거리 기반 패치 정의
    patch_radius_3d = 0.5 / level / focal * anchor_depth
    patch_mask = (distance_to_anchor < patch_radius_3d)

    # 3. 패치별 XYZ shift 정렬
    local_scale, local_shift = align_points_scale_xyz_shift(pred_patch, gt_patch)
    pred_aligned = local_scale * pred_patch + local_shift

    # 4. 패치별 손실 계산
    loss = (|pred_aligned - gt_patch| * weight).mean()

    return loss
```

### 4.3 Multi-Scale Loss 전략

```
Level 4:  Global (전체 이미지)     → 전역 기하 구조
Level 16: Medium patches (1/16)   → 중간 구조
Level 64: Fine patches (1/64)     → 세부 구조
```

### 4.4 기타 손실 함수

| 손실 함수 | 용도 | 파일 위치 |
|----------|------|----------|
| `normal_loss` | 노말 방향 일관성 | `losses.py:209-243` |
| `edge_loss` | 엣지 방향 보존 | `losses.py:246-268` |
| `mask_bce_loss` | 마스크 예측 | `losses.py:277-280` |
| `metric_scale_loss` | 스케일 정확도 (v2) | `losses.py:283-285` |
| `normal_map_loss` | 노말 맵 직접 감독 (v2) | `losses.py:288-293` |

## 5. 주요 유틸리티

### 카메라 파라미터 복원

**파일**: `moge/utils/geometry_torch.py:115-170`

```python
def recover_focal_shift(points, mask=None, focal=None):
    """
    Point map에서 focal length와 z-shift 복원

    수학적 모델:
    - UV = (X/Z, Y/Z) * focal
    - 최소자승법으로 focal, shift 추정
    """
    # CPU에서 최적화 (더 안정적)
    optim_shift, optim_focal = solve_optimal_focal_shift(uv_np, points_np)
    return focal, shift
```

### 깊이 맵 ↔ 포인트 맵 변환

```python
# 깊이 → 3D 포인트
points = utils3d.pt.depth_map_to_point_map(depth, intrinsics)

# 3D 포인트 → 깊이
depth = points[..., 2]
```

## 6. MoGe-1 vs MoGe-2 비교

| 항목 | MoGe-1 | MoGe-2 |
|------|--------|--------|
| **아키텍처** | 단일 Head 구조 | 모듈화된 Multi-Head |
| **출력** | Point map, Mask | + Normal map, Metric scale |
| **스케일** | Affine (상대적) | **Metric (절대 미터)** |
| **Normal 추정** | Point map에서 계산 | 별도 헤드로 직접 예측 |
| **파라미터** | 314M | 326M~331M |
| **추론 속도** | ~60ms | ~60ms (유사) |
| **학습 데이터** | 다양한 3D 데이터셋 | + Metric scale 데이터 |

### MoGe-2 주요 개선점

1. **Metric Scale 예측**: CLS 토큰에서 절대 스케일 추정
2. **Normal Head 분리**: 더 선명한 노말 맵 생성
3. **모듈화 설계**: 설정 파일 기반 유연한 구조
4. **Sparsity-aware Loss**: 희소 깊이 데이터 학습 개선

## 7. 추론 코드 예시

```python
import torch
from moge.model.v2 import MoGeModel

# 모델 로드
model = MoGeModel.from_pretrained("Ruicheng/moge-2-vitl-normal").cuda()

# 이미지 전처리 (0-1 범위, RGB)
image = torch.tensor(img / 255, dtype=torch.float32).permute(2, 0, 1)

# 추론
with torch.no_grad():
    output = model.infer(image.cuda())

# 결과 추출
points = output['points']      # [H, W, 3] - 3D 좌표 (미터)
depth = output['depth']        # [H, W] - 깊이 (미터)
normal = output['normal']      # [H, W, 3] - 노말 벡터
intrinsics = output['intrinsics']  # [3, 3] - 카메라 행렬
mask = output['mask']          # [H, W] - 유효 영역
```

## 8. 모델 특징 요약

| 특징 | 설명 |
|-----|------|
| **백본** | DINOv2 ViT-L/14 (사전학습 동결 가능) |
| **해상도** | 14x14 패치, 가변 토큰 수 (1200~3600) |
| **업샘플링** | Pixel Shuffle + Residual Conv |
| **정규화** | GroupNorm / LayerNorm |
| **활성화** | ReLU / SiLU |
| **출력 변환** | sinh_exp (큰 값 안정화) |
| **손실 함수** | Multi-scale Affine Invariant |
| **추론 정밀도** | FP16 지원 (2x 속도) |

## 9. 참고 논문

### MoGe-1
- **제목**: MoGe: Unlocking Accurate Monocular Geometry Estimation for Open-Domain Images with Optimal Training Supervision
- **학회**: CVPR 2025
- **arXiv**: [2410.19115](https://arxiv.org/abs/2410.19115)

### MoGe-2
- **제목**: MoGe-2: Accurate Monocular Geometry with Metric Scale and Sharp Details
- **arXiv**: [2507.02546](https://arxiv.org/abs/2507.02546)

### 핵심 기여
1. **Optimal Training Supervision**: 다중 스케일 정렬 기반 학습
2. **Affine Invariant Loss**: 스케일/시프트 불변 손실 함수
3. **Metric Scale Estimation**: 절대 스케일 복원 (MoGe-2)
4. **High-quality Normal**: 별도 헤드로 선명한 노말 맵 생성

---
*작성일: 2024-12-20*
