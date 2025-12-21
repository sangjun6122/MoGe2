# MoGe-2 Test Results

> MoGe-2: Accurate Monocular Geometry with Metric Scale and Sharp Details

[![arXiv](https://img.shields.io/badge/arXiv-2410.19115-b31b1b.svg)](https://arxiv.org/abs/2410.19115)
[![Project Page](https://img.shields.io/badge/Project-Page-blue)](https://wangrc.site/MoGe2Page/)
[![Hugging Face](https://img.shields.io/badge/🤗-Demo-yellow)](https://huggingface.co/spaces/Ruicheng/MoGe-2)

**Tested by**: Sangjun Song<br>
**Affiliation**: Sungkyunkwan University, Department of Smart Factory Convergence<br>
**Test Date**: 2025-12-20

---

## 📖 Project Background

### What is MoGe?

MoGe (Monocular Geometry Estimation) is Microsoft Research's state-of-the-art model that **extracts 3D geometry information from a single image**.

### Why MoGe-2?

| Feature | Traditional Depth Estimation | MoGe-2 |
|---------|------------------------------|--------|
| Output | Relative depth | **Absolute depth (Metric, in meters)** |
| Normal Map | Computed from depth (noisy) | **Directly predicted via separate head (sharp)** |
| Camera Info | Required | **Auto-estimated** |
| Practicality | For visualization only | **Actual 3D measurement possible** |

### 🎯 Test Objectives

- Verify MoGe-2 model operation in local environment
- Evaluate monocular image → 3D depth/normal map conversion performance
- Validate Metric Scale accuracy in various indoor/outdoor environments
- Test model response to 3D optical illusion murals (Anamorphic Art)

---

## 🖥️ Test Environment

| Item | Specification |
|------|---------------|
| Test Date | 2025-12-20 |
| OS | Linux (WSL2) 6.6.87.2-microsoft-standard-WSL2 |
| GPU | NVIDIA RTX 6000 Ada (48GB) |
| Python | 3.12.3 |
| PyTorch | 2.5.1+cu121 |
| CUDA | 12.1 |
| Model | Ruicheng/moge-2-vitl-normal (331M params) |

---

## 📷 Input Data

- **Number of images**: 3
- **Capture environments**: Outdoor field, Indoor aquarium, Indoor factory

<p float="left">
  <img src="custom_input/01_outdoor_field.jpg" width="250" />
  <img src="custom_input/02_indoor_aquarium.jpg" width="250" />
  <img src="custom_input/03_indoor_factory.jpg" width="250" />
</p>

| Image | Description | Original Resolution |
|-------|-------------|---------------------|
| 01_outdoor_field | Outdoor field (long distance) | 4032 x 3024 |
| 02_indoor_aquarium | Aquarium interior (medium distance) | 4032 x 3024 |
| 03_indoor_factory | Factory interior (short to medium distance) | 5712 x 4284 |

---

## 📊 Output Results

### ⚡ Inference Performance

| Metric | Value |
|--------|-------|
| Model loading time | 6.38s |
| Average inference time | **60.4ms** |
| Minimum inference time | 58.8ms |
| Maximum inference time | 61.4ms |

### 🖼️ Per-Image Results

#### 1. Outdoor Field (01_outdoor_field)

| Input | Depth Map | Normal Map |
|-------|-----------|------------|
| ![Input](custom_output/01_outdoor_field/input.png) | ![Depth](custom_output/01_outdoor_field/depth.png) | ![Normal](custom_output/01_outdoor_field/normal.png) |

- **Processing resolution**: 1536 x 1152
- **Inference time**: 61.1ms
- **Depth range**: 2.63m ~ 100.69m (Metric Scale)

#### 2. Aquarium (02_indoor_aquarium)

| Input | Depth Map | Normal Map |
|-------|-----------|------------|
| ![Input](custom_output/02_indoor_aquarium/input.png) | ![Depth](custom_output/02_indoor_aquarium/depth.png) | ![Normal](custom_output/02_indoor_aquarium/normal.png) |

- **Processing resolution**: 1536 x 1152
- **Inference time**: 61.4ms
- **Depth range**: 2.09m ~ 51.38m (Metric Scale)

#### 3. Factory Interior (03_indoor_factory)

| Input | Depth Map | Normal Map |
|-------|-----------|------------|
| ![Input](custom_output/03_indoor_factory/input.png) | ![Depth](custom_output/03_indoor_factory/depth.png) | ![Normal](custom_output/03_indoor_factory/normal.png) |

- **Processing resolution**: 1536 x 1152
- **Inference time**: 58.8ms
- **Depth range**: 1.88m ~ 16.91m (Metric Scale)

### 🎨 3D Optical Illusion Murals (Anamorphic Street Art)

Testing how MoGe perceives 3D optical illusion murals. The model was "fooled" by the illusion art as intended, perceiving it as actual 3D.

#### 4. Bird Mural (04_mural_bird)

| Input | Depth Map | Normal Map |
|-------|-----------|------------|
| ![Input](custom_input/04_mural_bird.jpg) | ![Depth](custom_output/04_mural_bird/depth.png) | ![Normal](custom_output/04_mural_bird/normal.png) |

- **Inference time**: 69.3ms
- **Depth range**: 2.40m ~ 9.99m
- **Observation**: Depth estimated as if the bird is protruding from the wall

#### 5. Hyena Mural (05_mural_hyena)

| Input | Depth Map | Normal Map |
|-------|-----------|------------|
| ![Input](custom_input/05_mural_hyena.jpg) | ![Depth](custom_output/05_mural_hyena/depth.png) | ![Normal](custom_output/05_mural_hyena/normal.png) |

- **Inference time**: 82.7ms
- **Depth range**: 2.04m ~ 6.00m
- **Observation**: Distinguishes between the person (close) and hyena (medium distance)

#### 6. Frog Mural (06_mural_frog)

| Input | Depth Map | Normal Map |
|-------|-----------|------------|
| ![Input](custom_input/06_mural_frog.jpg) | ![Depth](custom_output/06_mural_frog/depth.png) | ![Normal](custom_output/06_mural_frog/normal.png) |

- **Inference time**: 64.1ms
- **Depth range**: 1.98m ~ 10.44m
- **Observation**: Perceives the frog as protruding from the wall

Source: 3D stereoscopic mural graffiti artwork by Mexican artist Odeith

---

## 🚀 Reproduction Guide

### 📋 System Requirements

| Item | Minimum | Recommended |
|------|---------|-------------|
| GPU | NVIDIA GPU (6GB+ VRAM) | RTX 3080 / RTX 4080 or higher |
| CUDA | 11.8 or higher | 12.1 |
| Python | 3.8 or higher | 3.10~3.12 |
| RAM | 8GB | 16GB or higher |
| Storage | 5GB (model + dependencies) | 10GB |

### 🔧 Prerequisites

```bash
# Check CUDA version
nvcc --version
nvidia-smi

# Check Python version
python --version
```

### 📦 Step 1: Clone Repository

```bash
git clone https://github.com/microsoft/MoGe.git
cd MoGe
```

### 🐍 Step 2: Create Virtual Environment

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# Linux/Mac:
source venv/bin/activate
# Windows:
venv\Scripts\activate
```

### 📥 Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### ▶️ Step 4: Run Basic Test

```bash
# Inference with example images (save maps, glb, ply)
python moge/scripts/infer.py -i example_images/ -o output/ --maps --glb --ply --fp16
```

**Expected output:**
```
Inference: 100%|██████████| 10/10 [00:15<00:00,  1.50s/it]
```

> **Note**: On first run, the model (~1.3GB) will be downloaded automatically.

### 🌐 Step 5: Run Web Demo (Optional)

```bash
# Run Gradio demo
python moge/scripts/app.py --share
```

Access http://localhost:7860 in your browser to upload images and view 3D reconstruction results.

### 🖼️ Step 6: Test with Your Own Images

```bash
# Single image inference
python moge/scripts/infer.py -i YOUR_IMAGE.jpg -o output/ --maps --glb --fp16

# Inference for all images in a folder
python moge/scripts/infer.py -i YOUR_FOLDER/ -o output/ --maps --glb --fp16
```

### 📁 Output File Structure

```
output/
├── YOUR_IMAGE/
│   ├── image.png       # Input image
│   ├── depth.png       # Depth map (color)
│   ├── normal.png      # Normal map
│   ├── mask.png        # Valid region mask
│   └── mesh.glb        # 3D mesh (with texture)
```

### 🔥 Troubleshooting

#### CUDA Out of Memory (OOM)
```bash
# Solution 1: Use FP16 (recommended by default)
python moge/scripts/infer.py -i image.jpg -o output/ --fp16

# Solution 2: Lower resolution (--resolution-level)
python moge/scripts/infer.py -i image.jpg -o output/ --resolution-level 7

# Solution 3: Use CPU (slow)
python moge/scripts/infer.py -i image.jpg -o output/ --device cpu
```

#### PyTorch/CUDA Version Mismatch
```bash
# Install for CUDA 12.1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install for CUDA 11.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

#### Gradio Web Demo Not Accessible
```bash
# Allow external access (--share option)
python moge/scripts/app.py --share

# Specify port
python moge/scripts/app.py --server-port 7861
```

#### Windows Environment
```bash
# Git Bash or WSL2 recommended
# Be careful with path issues when running in PowerShell
python moge\scripts\infer.py -i image.jpg -o output\ --maps --fp16
```

### ⏱️ Expected Inference Time

| GPU | Resolution | FP16 | Inference Time |
|-----|------------|------|----------------|
| RTX 4090 | 1536x1152 | Yes | ~40ms |
| RTX 3090 | 1536x1152 | Yes | ~60ms |
| RTX 6000 Ada | 1536x1152 | Yes | ~60ms |
| RTX 3080 | 1536x1152 | Yes | ~80ms |
| RTX 3060 | 1536x1152 | Yes | ~120ms |

---

## 📤 Model Output Description

| Output | Format | Description |
|--------|--------|-------------|
| `points` | (H, W, 3) | 3D point map (in meters, Metric Scale) |
| `depth` | (H, W) | Depth map (in meters) |
| `normal` | (H, W, 3) | Normal map (OpenCV coordinate system) |
| `mask` | (H, W) | Valid pixel mask |
| `intrinsics` | (3, 3) | Camera intrinsic parameters |

---

## 📂 File Structure

```
test_results/
├── README.md                    # This document (test results)
├── CODE_REVIEW.md               # Code review document
├── run_custom_test.py           # Custom test script
├── run_inference_test.py        # Inference test script
├── custom_input/                # Input images
│   ├── 01_outdoor_field.jpg
│   ├── 02_indoor_aquarium.jpg
│   ├── 03_indoor_factory.jpg
│   ├── 04_mural_bird.jpg
│   ├── 05_mural_hyena.jpg
│   └── 06_mural_frog.jpg
└── custom_output/               # Output results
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

## 🔗 References

- [MoGe GitHub](https://github.com/microsoft/MoGe)
- [MoGe-2 Project Page](https://wangrc.site/MoGe2Page/)
- [Hugging Face Demo](https://huggingface.co/spaces/Ruicheng/MoGe-2)
- [Paper (arXiv)](https://arxiv.org/abs/2507.02546)

---

## 📝 Citation

```bibtex
@article{wang2024moge,
  title={MoGe: Unlocking Accurate Monocular Geometry Estimation for Open-Domain Images with Optimal Training Supervision},
  author={Wang, Ruicheng and Xu, Sicheng and Dai, Cassie and Xiang, Jianfeng and Deng, Yu and Tong, Xin and Yang, Jiaolong},
  journal={arXiv preprint arXiv:2410.19115},
  year={2024}
}
```

---
*Test Date: 2025-12-20*
