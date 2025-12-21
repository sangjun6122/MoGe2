# MoGe-2 Model Evaluation Report

> Technical Review: MoGe-2 - Accurate Monocular Geometry with Metric Scale and Sharp Details

**Original Author Links:**<br>
[![arXiv](https://img.shields.io/badge/arXiv-2410.19115-b31b1b.svg)](https://arxiv.org/abs/2410.19115)
[![Project Page](https://img.shields.io/badge/Project-Page-blue)](https://wangrc.site/MoGe2Page/)
[![Hugging Face](https://img.shields.io/badge/🤗-Demo-yellow)](https://huggingface.co/spaces/Ruicheng/MoGe-2)

---

**Reviewer**: Sangjun Song<br>
**Affiliation**: Sungkyunkwan University, Department of Smart Factory Convergence<br>
**Review Date**: 2025-12-20

**Related Documents**: [📄 Code Architecture Review (CODE_REVIEW.md)](CODE_REVIEW.md)

---

## 📋 Table of Contents

- [Executive Summary](#-executive-summary)
- [Model Overview](#-model-overview)
- [Evaluation Environment](#️-evaluation-environment)
- [Test Dataset](#-test-dataset)
- [Evaluation Results](#-evaluation-results)
- [Technical Assessment](#-technical-assessment)
- [Reproduction Guide](#-reproduction-guide)
- [Model Output Specification](#-model-output-specification)
- [File Structure](#-file-structure)
- [References](#-references)
- [Citation](#-citation)

---

## 📋 Executive Summary

This report presents an independent technical evaluation of **MoGe-2**, Microsoft Research's monocular geometry estimation model. The evaluation assesses the model's performance across diverse real-world scenarios, including challenging cases such as optical illusion art.

### Key Findings

| Criterion | Assessment | Notes |
|-----------|------------|-------|
| **Inference Speed** | Excellent | 60ms average on RTX 6000 Ada |
| **Metric Scale Accuracy** | Good | Reasonable depth ranges in real environments |
| **Normal Map Quality** | Excellent | Sharp, detailed surface normals |
| **Ease of Deployment** | Very Good | Simple API, automatic model download |
| **Edge Case Handling** | Interesting | "Fooled" by 3D illusion art as expected |

**Overall Recommendation**: MoGe-2 demonstrates strong performance for monocular 3D geometry extraction. Recommended for applications requiring metric-scale depth estimation without camera calibration.

---

## 📖 Model Overview

### What is MoGe?

MoGe (Monocular Geometry Estimation) is a state-of-the-art model that **extracts 3D geometry information from a single image**.

### MoGe-2 Advantages Over Traditional Methods

| Feature | Traditional Depth Estimation | MoGe-2 |
|---------|------------------------------|--------|
| Output | Relative depth | **Absolute depth (Metric, in meters)** |
| Normal Map | Computed from depth (noisy) | **Directly predicted via separate head (sharp)** |
| Camera Info | Required | **Auto-estimated** |
| Practicality | For visualization only | **Actual 3D measurement possible** |

### 🎯 Evaluation Objectives

1. Verify local deployment and inference pipeline
2. Assess depth/normal map quality across varied environments
3. Evaluate metric scale accuracy (indoor vs outdoor)
4. Test model robustness with adversarial inputs (optical illusions)

---

## 🖥️ Evaluation Environment

| Item | Specification |
|------|---------------|
| OS | Linux (WSL2) 6.6.87.2-microsoft-standard-WSL2 |
| GPU | NVIDIA RTX 6000 Ada (48GB) |
| Python | 3.12.3 |
| PyTorch | 2.5.1+cu121 |
| CUDA | 12.1 |
| Model | Ruicheng/moge-2-vitl-normal (331M params) |

---

## 📷 Test Dataset

### Standard Test Cases

- **Number of images**: 3
- **Environments**: Outdoor (long-range), Indoor aquarium (medium-range), Indoor factory (short-range)

<p float="left">
  <img src="custom_input/01_outdoor_field.jpg" width="250" />
  <img src="custom_input/02_indoor_aquarium.jpg" width="250" />
  <img src="custom_input/03_indoor_factory.jpg" width="250" />
</p>

| Image | Environment | Distance Range | Original Resolution |
|-------|-------------|----------------|---------------------|
| 01_outdoor_field | Outdoor field | Long (>10m) | 4032 x 3024 |
| 02_indoor_aquarium | Aquarium interior | Medium (2-50m) | 4032 x 3024 |
| 03_indoor_factory | Factory interior | Short-Medium (1-20m) | 5712 x 4284 |

### Adversarial Test Cases (3D Optical Illusions)

To evaluate model robustness, we tested with **anamorphic street art** - 2D paintings designed to appear 3D from specific viewpoints.

---

## 📊 Evaluation Results

### ⚡ Performance Metrics

| Metric | Value | Assessment |
|--------|-------|------------|
| Model loading time | 6.38s | Acceptable (one-time cost) |
| Average inference time | **60.4ms** | Excellent (16+ FPS possible) |
| Minimum inference time | 58.8ms | Consistent |
| Maximum inference time | 61.4ms | Low variance |

**Observation**: Inference time is highly consistent (~3ms variance), indicating stable GPU utilization.

### 🖼️ Standard Environment Results

#### 1. Outdoor Field (Long-Range Test)

| Input | Depth Map | Normal Map |
|-------|-----------|------------|
| ![Input](custom_output/01_outdoor_field/input.png) | ![Depth](custom_output/01_outdoor_field/depth.png) | ![Normal](custom_output/01_outdoor_field/normal.png) |

| Metric | Value |
|--------|-------|
| Processing resolution | 1536 x 1152 |
| Inference time | 61.1ms |
| Depth range | 2.63m ~ 100.69m |

**Analysis**: The model successfully estimates long-range outdoor geometry. The ~100m maximum depth demonstrates the metric scale capability for distant objects.

#### 2. Aquarium (Medium-Range Test)

| Input | Depth Map | Normal Map |
|-------|-----------|------------|
| ![Input](custom_output/02_indoor_aquarium/input.png) | ![Depth](custom_output/02_indoor_aquarium/depth.png) | ![Normal](custom_output/02_indoor_aquarium/normal.png) |

| Metric | Value |
|--------|-------|
| Processing resolution | 1536 x 1152 |
| Inference time | 61.4ms |
| Depth range | 2.09m ~ 51.38m |

**Analysis**: Glass surfaces and reflections are challenging for depth estimation. The model produces reasonable results despite the complex indoor lighting.

#### 3. Factory Interior (Short-Range Test)

| Input | Depth Map | Normal Map |
|-------|-----------|------------|
| ![Input](custom_output/03_indoor_factory/input.png) | ![Depth](custom_output/03_indoor_factory/depth.png) | ![Normal](custom_output/03_indoor_factory/normal.png) |

| Metric | Value |
|--------|-------|
| Processing resolution | 1536 x 1152 |
| Inference time | 58.8ms |
| Depth range | 1.88m ~ 16.91m |

**Analysis**: Industrial environments with machinery and equipment are well-handled. The normal map captures surface orientations clearly.

### 🎨 Adversarial Test: 3D Optical Illusion Murals

**Purpose**: Test how the model handles deceptive visual inputs designed to trick human perception.

**Hypothesis**: If the model relies purely on visual cues (as humans do), it should be "fooled" by the illusions.

#### 4. Bird Mural (Odeith Artwork)

| Input | Depth Map | Normal Map |
|-------|-----------|------------|
| ![Input](custom_input/04_mural_bird.jpg) | ![Depth](custom_output/04_mural_bird/depth.png) | ![Normal](custom_output/04_mural_bird/normal.png) |

| Metric | Value |
|--------|-------|
| Inference time | 69.3ms |
| Depth range | 2.40m ~ 9.99m |

**Finding**: The model estimates depth as if the bird is protruding from the wall - exactly as the illusion intends.

#### 5. Hyena Mural

| Input | Depth Map | Normal Map |
|-------|-----------|------------|
| ![Input](custom_input/05_mural_hyena.jpg) | ![Depth](custom_output/05_mural_hyena/depth.png) | ![Normal](custom_output/05_mural_hyena/normal.png) |

| Metric | Value |
|--------|-------|
| Inference time | 82.7ms |
| Depth range | 2.04m ~ 6.00m |

**Finding**: The model correctly distinguishes the real person (close) from the painted hyena (perceived as further away).

#### 6. Frog Mural

| Input | Depth Map | Normal Map |
|-------|-----------|------------|
| ![Input](custom_input/06_mural_frog.jpg) | ![Depth](custom_output/06_mural_frog/depth.png) | ![Normal](custom_output/06_mural_frog/normal.png) |

| Metric | Value |
|--------|-------|
| Inference time | 64.1ms |
| Depth range | 1.98m ~ 10.44m |

**Finding**: The frog is perceived as a 3D object protruding from the wall surface.

**Adversarial Test Conclusion**: MoGe-2 processes visual information similarly to human perception, making it susceptible to the same optical illusions. This is expected behavior for a vision-based model trained on natural images.

*Artwork source: 3D stereoscopic mural graffiti by Portuguese artist Odeith*

---

## 🔍 Technical Assessment

### Strengths

| Aspect | Details |
|--------|---------|
| **Metric Scale** | Outputs absolute depth in meters without camera calibration |
| **Normal Quality** | Dedicated normal prediction head produces sharp, accurate surface normals |
| **Speed** | Real-time capable (~60ms per frame) |
| **Robustness** | Handles diverse environments (indoor/outdoor, various lighting) |
| **Deployment** | Simple API, automatic Hugging Face model download |

### Limitations

| Aspect | Details |
|--------|---------|
| **Reflective Surfaces** | Glass and mirrors may produce artifacts |
| **Adversarial Inputs** | Susceptible to optical illusions (by design) |
| **Model Size** | 331M parameters, requires ~1.3GB download |
| **GPU Memory** | Requires 6GB+ VRAM for comfortable inference |

### Use Case Recommendations

| Application | Suitability | Notes |
|-------------|-------------|-------|
| 3D Reconstruction | Excellent | Metric scale enables accurate measurements |
| Robotics / Navigation | Good | Real-time speed, but verify calibration |
| AR/VR Content Creation | Excellent | High-quality depth and normals |
| Industrial Inspection | Good | Consider domain-specific fine-tuning |
| Autonomous Driving | Caution | Test thoroughly with domain data |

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

## 📤 Model Output Specification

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
evaluation_results/
├── README.md                    # This evaluation report
├── CODE_REVIEW.md               # Code architecture review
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
*Review Date: 2025-12-20*
