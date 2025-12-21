# MoGe-2 Code Architecture Review

<p align="center">
  <img src="https://raw.githubusercontent.com/microsoft/MoGe/main/assets/logo.png" alt="MoGe Logo" width="200"/>
</p>

<p align="center">
  <strong>Technical Analysis: Accurate Monocular Geometry with Metric Scale and Sharp Details</strong>
</p>

<p align="center">
  <strong>Original Author Links:</strong><br>
  <a href="https://arxiv.org/abs/2410.19115"><img src="https://img.shields.io/badge/arXiv-2410.19115-b31b1b.svg" alt="arXiv"></a>
  <a href="https://wangrc.site/MoGe2Page/"><img src="https://img.shields.io/badge/Project-Page-blue" alt="Project Page"></a>
  <a href="https://github.com/microsoft/MoGe"><img src="https://img.shields.io/badge/GitHub-MoGe-black" alt="GitHub"></a>
  <a href="https://huggingface.co/spaces/Ruicheng/MoGe-2"><img src="https://img.shields.io/badge/🤗-Demo-yellow" alt="Demo"></a>
</p>

---

<p align="center">
  <strong>Reviewer:</strong> Sangjun Song<br>
  <strong>Affiliation:</strong> Sungkyunkwan University, Department of Smart Factory Convergence<br>
  <strong>Review Date:</strong> 2025-12-20
</p>

---

## 📋 Table of Contents

- [Review Summary](#-review-summary)
- [Project Structure](#-project-structure)
- [Model Architecture](#-model-architecture)
- [Core Code Analysis](#-core-code-analysis)
- [Loss Functions](#-loss-functions)
- [Inference Pipeline](#-inference-pipeline)
- [Version Comparison](#-moge-1-vs-moge-2-comparison)
- [Code Example](#-code-example)
- [Technical Summary](#-technical-summary)
- [References](#-references)

---

## 📋 Review Summary

This document provides an in-depth architectural review of the MoGe-2 codebase. The analysis covers the model design, key modules, training methodology, and implementation quality.

### Code Quality Assessment

| Criterion | Rating | Notes |
|-----------|--------|-------|
| **Architecture Design** | ★★★★★ | Clean modular structure with separated heads |
| **Code Readability** | ★★★★☆ | Well-organized, could use more docstrings |
| **Modularity** | ★★★★★ | Excellent separation of concerns |
| **Extensibility** | ★★★★★ | Config-driven, easy to add new components |
| **Performance** | ★★★★★ | FP16 support, efficient inference pipeline |
| **Documentation** | ★★★☆☆ | Basic README, limited inline comments |

---

## 📂 Project Structure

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

**Structural Assessment**: The codebase follows a clean, modular organization. Separation between model definition, training logic, and utilities enables easy maintenance and extension.

---

## 🏗️ Model Architecture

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

### Component Breakdown

| Component | Role | Output Shape | Quality |
|-----------|------|--------------|---------|
| **DINOv2Encoder** | Image feature extraction | `[B, C, H/14, W/14]` | ★★★★★ |
| **Neck (ConvStack)** | Multi-scale feature fusion | `[B, C, H, W]` (5 levels) | ★★★★★ |
| **PointsHead** | 3D point map prediction | `[B, H, W, 3]` | ★★★★☆ |
| **NormalHead** | Normal map prediction (v2) | `[B, H, W, 3]` | ★★★★★ |
| **MaskHead** | Valid region mask | `[B, H, W]` | ★★★★☆ |
| **ScaleHead** | Metric scale (v2) | `[B, 1]` | ★★★★★ |

---

## 🔍 Core Code Analysis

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

**Design Strengths**:
- Config-driven architecture enables easy experimentation
- Optional heads allow flexible model variants
- Clear separation between encoder, neck, and heads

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

    # 5. Post-processing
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
        self.backbone = dinov2_vitl14(pretrained=False)
        self.output_projections = nn.ModuleList([
            nn.Conv2d(dim_features, dim_out, kernel_size=1)
            for _ in range(num_features)
        ])
        self.register_buffer("image_mean", torch.tensor([0.485, 0.456, 0.406]))
        self.register_buffer("image_std", torch.tensor([0.229, 0.224, 0.225]))

    def forward(self, image, token_rows, token_cols):
        image_14 = F.interpolate(image, (token_rows * 14, token_cols * 14))
        image_14 = (image_14 - self.image_mean) / self.image_std
        features = self.backbone.get_intermediate_layers(image_14, n=self.intermediate_layers)
        x = torch.stack([proj(feat) for proj, feat in zip(self.output_projections, features)]).sum(dim=0)
        return x, cls_token
```

### 3.4 ConvStack (Neck & Heads)

**5-Level Pyramid Structure**:
```
Level 0: H/14 × W/14 (ViT output)
Level 1: H/7  × W/7  (2x upsample)
Level 2: H/4  × W/4  (2x upsample)
Level 3: H/2  × W/2  (2x upsample)
Level 4: H    × W    (2x upsample, final output)
```

---

## 📉 Loss Functions

### Multi-Scale Loss Strategy

```
Level 4:  Global (entire image)     → Global geometry structure
Level 16: Medium patches (1/16)     → Medium structure
Level 64: Fine patches (1/64)       → Fine structure
```

### Complete Loss Function Set

| Loss Function | Purpose | File Location |
|---------------|---------|---------------|
| `affine_invariant_global_loss` | Global geometry alignment | `losses.py:30-69` |
| `affine_invariant_local_loss` | Local patch alignment | `losses.py:112-206` |
| `normal_loss` | Normal direction consistency | `losses.py:209-243` |
| `edge_loss` | Edge direction preservation | `losses.py:246-268` |
| `mask_bce_loss` | Mask prediction | `losses.py:277-280` |
| `metric_scale_loss` | Scale accuracy (v2) | `losses.py:283-285` |
| `normal_map_loss` | Normal map direct supervision (v2) | `losses.py:288-293` |

---

## ⚡ Inference Pipeline

**File**: `moge/model/v2.py:194-303`

```python
@torch.inference_mode()
def infer(self, image, num_tokens=None, resolution_level=9, fov_x=None):
    # 1. Forward pass (FP16 mixed precision)
    with torch.autocast(device_type='cuda', dtype=torch.float16):
        output = self.forward(image, num_tokens=num_tokens)

    # 2. Recover camera intrinsic parameters
    if fov_x is None:
        focal, shift = recover_focal_shift(points, mask_binary)

    # 3. Apply metric scale
    if metric_scale is not None:
        points *= metric_scale
        depth *= metric_scale

    return {'points': points, 'depth': depth, 'intrinsics': intrinsics, 'mask': mask}
```

**Performance Optimizations**:
- FP16 inference for 2x speed improvement
- Inference mode decorator for memory efficiency
- Optional projection constraint for geometric consistency

---

## 📊 MoGe-1 vs MoGe-2 Comparison

| Aspect | MoGe-1 | MoGe-2 |
|--------|--------|--------|
| **Architecture** | Single Head | Modularized Multi-Head |
| **Output** | Point map, Mask | + Normal map, Metric scale |
| **Scale** | Affine (relative) | **Metric (absolute meters)** |
| **Normal estimation** | Computed from point map | Directly predicted |
| **Parameters** | 314M | 326M~331M |
| **Inference speed** | ~60ms | ~60ms (similar) |

### MoGe-2 Key Improvements

1. **Metric Scale Prediction**: CLS token repurposed for absolute scale estimation
2. **Separate Normal Head**: Generates sharper, more accurate normal maps
3. **Modular Design**: Config-driven flexibility for experimentation
4. **Sparsity-aware Loss**: Improved learning from sparse depth supervision

---

## 💡 Code Example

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

---

## 📝 Technical Summary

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

---

## 🔍 Strengths & Areas for Improvement

### Strengths

| Aspect | Details |
|--------|---------|
| **Modular Architecture** | Clean separation of encoder, neck, and heads |
| **Config-Driven** | Easy experimentation with different architectures |
| **Performance** | FP16 support, efficient inference pipeline |
| **Novel Contributions** | CLS token for scale, separate normal head |

### Areas for Improvement

| Aspect | Suggestion |
|--------|------------|
| **Documentation** | Add comprehensive docstrings to all functions |
| **Unit Tests** | Expand test coverage for utilities |
| **Examples** | More usage examples for different applications |
| **Memory Efficiency** | Gradient checkpointing for training large batches |

---

## 📚 References

### Papers

| Version | Title | Link |
|---------|-------|------|
| MoGe-1 | MoGe: Unlocking Accurate Monocular Geometry Estimation for Open-Domain Images with Optimal Training Supervision | [arXiv:2410.19115](https://arxiv.org/abs/2410.19115) |
| MoGe-2 | MoGe-2: Accurate Monocular Geometry with Metric Scale and Sharp Details | [arXiv:2507.02546](https://arxiv.org/abs/2507.02546) |

### Key Contributions

1. **Optimal Training Supervision**: Multi-scale alignment-based learning
2. **Affine Invariant Loss**: Scale/shift invariant loss function
3. **Metric Scale Estimation**: Absolute scale recovery (MoGe-2)
4. **High-quality Normal**: Sharp normal map generation via separate head

---

<p align="center">
  <em>Review Date: 2025-12-20</em>
</p>
