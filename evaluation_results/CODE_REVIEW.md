# MoGe Code Review

> MoGe-2: Accurate Monocular Geometry with Metric Scale and Sharp Details

**Reviewed by**: Sangjun Song<br>
**Affiliation**: Sungkyunkwan University, Department of Smart Factory Convergence<br>
**Review Date**: 2025-12-20

---

## 1. Project Structure

```
MoGe/
├── moge/
│   ├── model/              # Core models
│   │   ├── v1.py           # MoGe-1 model class
│   │   ├── v2.py           # MoGe-2 model class
│   │   ├── modules.py      # Common modules (encoder, heads)
│   │   └── dinov2/         # DINOv2 backbone
│   ├── train/              # Training related
│   │   ├── losses.py       # Loss functions
│   │   └── dataloader.py   # Data loader
│   ├── utils/              # Utilities
│   │   ├── geometry_torch.py   # Geometry transforms (PyTorch)
│   │   ├── geometry_numpy.py   # Geometry transforms (NumPy)
│   │   ├── alignment.py        # Alignment algorithms
│   │   └── io.py               # I/O (GLB, PLY)
│   ├── scripts/            # Execution scripts
│   │   ├── infer.py        # Inference script
│   │   ├── app.py          # Gradio web demo
│   │   └── train.py        # Training script
│   └── test/               # Evaluation
│       └── metrics.py      # Evaluation metrics
└── configs/                # Training configuration files
```

## 2. Model Architecture

### Overall Pipeline

```
Input Image [B, 3, H, W]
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
│   - UV coordinate concat      │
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

### Key Components

| Component | Role | Output Shape |
|-----------|------|--------------|
| **DINOv2Encoder** | Image feature extraction | `[B, C, H/14, W/14]` |
| **Neck (ConvStack)** | Multi-scale feature fusion | `[B, C, H, W]` (5 levels) |
| **PointsHead** | 3D point map prediction | `[B, H, W, 3]` |
| **NormalHead** | Normal map prediction (v2) | `[B, H, W, 3]` |
| **MaskHead** | Valid region mask | `[B, H, W]` |
| **ScaleHead** | Metric scale (v2) | `[B, 1]` |

## 3. Core Code Analysis

### 3.1 MoGe-2 Main Class

**File**: `moge/model/v2.py:22-193`

```python
class MoGeModel(nn.Module):
    def __init__(self,
        encoder: Dict[str, Any],
        neck: Dict[str, Any],
        points_head: Dict[str, Any] = None,
        mask_head: Dict[str, Any] = None,
        normal_head: Dict[str, Any] = None,  # MoGe-2 new
        scale_head: Dict[str, Any] = None,   # MoGe-2 new
        remap_output: str = 'linear',
        num_tokens_range: List[int] = [1200, 3600],
    ):
        self.encoder = DINOv2Encoder(**encoder)
        self.neck = ConvStack(**neck)
        # Conditional head creation (modularized)
        if points_head is not None:
            self.points_head = ConvStack(**points_head)
        if normal_head is not None:
            self.normal_head = ConvStack(**normal_head)
        ...
```

**Features**:
- Improved modularization compared to MoGe-1 (separated heads)
- Added Normal map + Metric Scale
- Configuration file-based structure definition

### 3.2 Forward Pass

**File**: `moge/model/v2.py:138-192`

```python
def forward(self, image: torch.Tensor, num_tokens: int):
    # 1. Backbone encoding
    features, cls_token = self.encoder(image, base_h, base_w, return_class_token=True)

    # 2. UV coordinate concat (aspect ratio awareness)
    for level in range(5):
        uv = normalized_view_plane_uv(width, height, aspect_ratio)
        features[level] = torch.concat([features[level], uv], dim=1)

    # 3. Feature fusion with Neck
    features = self.neck(features)

    # 4. Prediction from each head
    points = self.points_head(features)[-1]
    normal = self.normal_head(features)[-1]
    mask = self.mask_head(features)[-1]
    metric_scale = self.scale_head(cls_token)

    # 5. Post-processing (remap, normalize, sigmoid)
    points = self._remap_points(points)  # sinh_exp transform
    normal = F.normalize(normal, dim=-1)
    mask = mask.sigmoid()
    metric_scale = metric_scale.exp()

    return {'points': points, 'normal': normal, 'mask': mask, 'metric_scale': metric_scale}
```

### 3.3 DINOv2 Encoder

**File**: `moge/model/modules.py:71-136`

```python
class DINOv2Encoder(nn.Module):
    def __init__(self, backbone: str, intermediate_layers: List[int], dim_out: int):
        # Load DINOv2 backbone
        self.backbone = dinov2_vitl14(pretrained=False)

        # Multi-layer output projection
        self.output_projections = nn.ModuleList([
            nn.Conv2d(dim_features, dim_out, kernel_size=1)
            for _ in range(num_features)
        ])

        # ImageNet normalization
        self.register_buffer("image_mean", torch.tensor([0.485, 0.456, 0.406]))
        self.register_buffer("image_std", torch.tensor([0.229, 0.224, 0.225]))

    def forward(self, image, token_rows, token_cols):
        # 1. Image resize (multiple of 14)
        image_14 = F.interpolate(image, (token_rows * 14, token_cols * 14))

        # 2. Normalization
        image_14 = (image_14 - self.image_mean) / self.image_std

        # 3. Extract intermediate layers (multi-scale)
        features = self.backbone.get_intermediate_layers(image_14, n=self.intermediate_layers)

        # 4. Projection and summation
        x = torch.stack([proj(feat) for proj, feat in zip(self.output_projections, features)]).sum(dim=0)

        return x, cls_token
```

**Key Mechanisms**:
- 14x14 patch-based ViT architecture
- Multi-scale feature extraction from intermediate layers
- CLS token used for metric scale prediction

### 3.4 ConvStack (Neck & Heads)

**File**: `moge/model/modules.py:195-254`

```python
class ConvStack(nn.Module):
    def __init__(self, dim_in, dim_res_blocks, dim_out, resamplers):
        # Input projection
        self.input_blocks = nn.ModuleList([
            nn.Conv2d(dim_in, dim_res_block, kernel_size=1)
        ])

        # Upsamplers (Pixel Shuffle)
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

**5-Level Pyramid Structure**:
```
Level 0: H/14 × W/14 (ViT output)
Level 1: H/7  × W/7  (2x upsample)
Level 2: H/4  × W/4  (2x upsample)
Level 3: H/2  × W/2  (2x upsample)
Level 4: H    × W    (2x upsample, final output)
```

### 3.5 UV Coordinate Utilization (Aspect Ratio Awareness)

**File**: `moge/utils/geometry_torch.py:40-52`

```python
def normalized_view_plane_uv(width, height, aspect_ratio=None):
    """
    UV coordinates: normalized based on image diagonal
    - Top-left: (-w/diag, -h/diag)
    - Bottom-right: (+w/diag, +h/diag)
    """
    span_x = aspect_ratio / (1 + aspect_ratio ** 2) ** 0.5
    span_y = 1 / (1 + aspect_ratio ** 2) ** 0.5

    u = torch.linspace(-span_x, span_x, width)
    v = torch.linspace(-span_y, span_y, height)

    return torch.stack(torch.meshgrid(u, v), dim=-1)
```

**Purpose**: Provides consistent geometry information when processing images with various aspect ratios

### 3.6 Inference Pipeline

**File**: `moge/model/v2.py:194-303`

```python
@torch.inference_mode()
def infer(self, image, num_tokens=None, resolution_level=9, fov_x=None):
    # 1. Forward pass (FP16 mixed precision)
    with torch.autocast(device_type='cuda', dtype=torch.float16):
        output = self.forward(image, num_tokens=num_tokens)

    # 2. Mask binarization
    mask_binary = mask > 0.5

    # 3. Recover camera intrinsic parameters
    if fov_x is None:
        # Estimate focal, shift from point map
        focal, shift = recover_focal_shift(points, mask_binary)
    else:
        # Use known FoV
        focal = aspect_ratio / sqrt(1 + aspect_ratio²) / tan(fov_x/2)

    # 4. Generate intrinsics matrix
    intrinsics = intrinsics_from_focal_center(fx, fy, 0.5, 0.5)

    # 5. Calculate depth
    depth = points[..., 2] + shift

    # 6. (Optional) Apply projection constraint
    if force_projection:
        points = depth_map_to_point_map(depth, intrinsics)

    # 7. Apply metric scale (MoGe-2)
    if metric_scale is not None:
        points *= metric_scale
        depth *= metric_scale

    return {'points': points, 'depth': depth, 'intrinsics': intrinsics, 'mask': mask}
```

## 4. Loss Functions (Training)

### 4.1 Affine Invariant Global Loss

**File**: `moge/train/losses.py:30-69`

```python
def affine_invariant_global_loss(pred_points, gt_points, align_resolution=64):
    """
    Calculate L1 loss after global alignment

    Key idea:
    - Align prediction/GT with Scale + Z-shift
    - Apply inverse depth weighting (closer objects are more important)
    """
    # 1. Downsample to low resolution (efficiency)
    pred_lr, gt_lr = masked_nearest_resize(pred, gt, size=(64, 64))

    # 2. Optimize Scale + Z-shift
    scale, shift = align_points_scale_z_shift(pred_lr, gt_lr, weight)

    # 3. Apply alignment
    pred_aligned = scale * pred + shift

    # 4. Inverse depth weighted L1 loss
    weight = 1 / gt_points[..., 2]
    loss = (|pred_aligned - gt| * weight).mean()

    return loss
```

### 4.2 Affine Invariant Local Loss

**File**: `moge/train/losses.py:112-206`

```python
def affine_invariant_local_loss(pred_points, gt_points, focal, level=16):
    """
    Local patch-based alignment loss

    Key idea:
    - Divide image into patches at various scales
    - Independent alignment per patch (preserves fine structure)
    """
    # 1. Sample patch anchors (importance-based)
    anchor_weights = compute_anchor_sampling_weight(gt_points, mask, radius_2d, radius_3d)
    anchors = torch.multinomial(anchor_weights, num_patches)

    # 2. Define patches based on 3D distance
    patch_radius_3d = 0.5 / level / focal * anchor_depth
    patch_mask = (distance_to_anchor < patch_radius_3d)

    # 3. Per-patch XYZ shift alignment
    local_scale, local_shift = align_points_scale_xyz_shift(pred_patch, gt_patch)
    pred_aligned = local_scale * pred_patch + local_shift

    # 4. Calculate per-patch loss
    loss = (|pred_aligned - gt_patch| * weight).mean()

    return loss
```

### 4.3 Multi-Scale Loss Strategy

```
Level 4:  Global (entire image)     → Global geometry structure
Level 16: Medium patches (1/16)     → Medium structure
Level 64: Fine patches (1/64)       → Fine structure
```

### 4.4 Other Loss Functions

| Loss Function | Purpose | File Location |
|---------------|---------|---------------|
| `normal_loss` | Normal direction consistency | `losses.py:209-243` |
| `edge_loss` | Edge direction preservation | `losses.py:246-268` |
| `mask_bce_loss` | Mask prediction | `losses.py:277-280` |
| `metric_scale_loss` | Scale accuracy (v2) | `losses.py:283-285` |
| `normal_map_loss` | Normal map direct supervision (v2) | `losses.py:288-293` |

## 5. Key Utilities

### Camera Parameter Recovery

**File**: `moge/utils/geometry_torch.py:115-170`

```python
def recover_focal_shift(points, mask=None, focal=None):
    """
    Recover focal length and z-shift from point map

    Mathematical model:
    - UV = (X/Z, Y/Z) * focal
    - Estimate focal, shift via least squares
    """
    # Optimize on CPU (more stable)
    optim_shift, optim_focal = solve_optimal_focal_shift(uv_np, points_np)
    return focal, shift
```

### Depth Map ↔ Point Map Conversion

```python
# Depth → 3D points
points = utils3d.pt.depth_map_to_point_map(depth, intrinsics)

# 3D points → Depth
depth = points[..., 2]
```

## 6. MoGe-1 vs MoGe-2 Comparison

| Item | MoGe-1 | MoGe-2 |
|------|--------|--------|
| **Architecture** | Single Head structure | Modularized Multi-Head |
| **Output** | Point map, Mask | + Normal map, Metric scale |
| **Scale** | Affine (relative) | **Metric (absolute meters)** |
| **Normal estimation** | Computed from point map | Directly predicted via separate head |
| **Parameters** | 314M | 326M~331M |
| **Inference speed** | ~60ms | ~60ms (similar) |
| **Training data** | Various 3D datasets | + Metric scale data |

### MoGe-2 Key Improvements

1. **Metric Scale Prediction**: Estimate absolute scale from CLS token
2. **Separate Normal Head**: Generate sharper normal maps
3. **Modular Design**: Flexible structure based on configuration files
4. **Sparsity-aware Loss**: Improved learning from sparse depth data

## 7. Inference Code Example

```python
import torch
from moge.model.v2 import MoGeModel

# Load model
model = MoGeModel.from_pretrained("Ruicheng/moge-2-vitl-normal").cuda()

# Image preprocessing (0-1 range, RGB)
image = torch.tensor(img / 255, dtype=torch.float32).permute(2, 0, 1)

# Inference
with torch.no_grad():
    output = model.infer(image.cuda())

# Extract results
points = output['points']      # [H, W, 3] - 3D coordinates (meters)
depth = output['depth']        # [H, W] - Depth (meters)
normal = output['normal']      # [H, W, 3] - Normal vectors
intrinsics = output['intrinsics']  # [3, 3] - Camera matrix
mask = output['mask']          # [H, W] - Valid region
```

## 8. Model Feature Summary

| Feature | Description |
|---------|-------------|
| **Backbone** | DINOv2 ViT-L/14 (can freeze pretrained) |
| **Resolution** | 14x14 patches, variable token count (1200~3600) |
| **Upsampling** | Pixel Shuffle + Residual Conv |
| **Normalization** | GroupNorm / LayerNorm |
| **Activation** | ReLU / SiLU |
| **Output transform** | sinh_exp (stabilizes large values) |
| **Loss function** | Multi-scale Affine Invariant |
| **Inference precision** | FP16 supported (2x speed) |

## 9. Reference Papers

### MoGe-1
- **Title**: MoGe: Unlocking Accurate Monocular Geometry Estimation for Open-Domain Images with Optimal Training Supervision
- **Conference**: CVPR 2025
- **arXiv**: [2410.19115](https://arxiv.org/abs/2410.19115)

### MoGe-2
- **Title**: MoGe-2: Accurate Monocular Geometry with Metric Scale and Sharp Details
- **arXiv**: [2507.02546](https://arxiv.org/abs/2507.02546)

### Key Contributions
1. **Optimal Training Supervision**: Multi-scale alignment-based learning
2. **Affine Invariant Loss**: Scale/shift invariant loss function
3. **Metric Scale Estimation**: Absolute scale recovery (MoGe-2)
4. **High-quality Normal**: Sharp normal map generation via separate head

---
*Review Date: 2025-12-20*
