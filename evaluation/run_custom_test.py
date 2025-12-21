#!/usr/bin/env python3
"""
MoGe-2 Custom Image Test Script
- Run inference on custom indoor/outdoor images
- Measure inference time
- Save results (depth map, normal map, point cloud, GLB)
"""

import os
import sys
import time
import json
import cv2
import torch
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from moge.model.v2 import MoGeModel

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_dir = Path(__file__).parent / "custom_input"
    output_dir = Path(__file__).parent / "custom_output"
    output_dir.mkdir(exist_ok=True)

    print("=" * 60)
    print("MoGe-2 Custom Image Test")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    print()

    # Load model
    print("Loading model...")
    load_start = time.time()
    model = MoGeModel.from_pretrained("Ruicheng/moge-2-vitl-normal").to(device)
    model.eval()
    load_time = time.time() - load_start
    print(f"Model loading complete: {load_time:.2f}s")
    print()

    # Test image list
    image_files = sorted(input_dir.glob("*.jpg")) + sorted(input_dir.glob("*.png"))
    print(f"Test images: {len(image_files)}")
    print()

    results = []
    inference_times = []

    # Warmup
    print("GPU warmup...")
    if image_files:
        warmup_img = cv2.cvtColor(cv2.imread(str(image_files[0])), cv2.COLOR_BGR2RGB)
        # Resize for warmup
        h, w = warmup_img.shape[:2]
        scale = min(1024 / max(h, w), 1.0)
        warmup_img = cv2.resize(warmup_img, (int(w * scale), int(h * scale)))
        warmup_tensor = torch.tensor(warmup_img / 255, dtype=torch.float32, device=device).permute(2, 0, 1)
        with torch.no_grad():
            _ = model.infer(warmup_tensor)
        torch.cuda.synchronize()
    print("Warmup complete")
    print()

    # Run inference for each image
    for img_path in image_files:
        print(f"Processing: {img_path.name}")

        # Load image
        input_image = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
        original_h, original_w = input_image.shape[:2]
        print(f"  Original resolution: {original_w} x {original_h}")

        # Resize high resolution images (memory saving)
        max_dim = 1536
        scale = min(max_dim / max(original_h, original_w), 1.0)
        if scale < 1.0:
            new_h, new_w = int(original_h * scale), int(original_w * scale)
            input_image_resized = cv2.resize(input_image, (new_w, new_h))
            print(f"  Resized: {new_w} x {new_h}")
        else:
            input_image_resized = input_image
            new_h, new_w = original_h, original_w

        # Convert to tensor
        input_tensor = torch.tensor(input_image_resized / 255, dtype=torch.float32, device=device).permute(2, 0, 1)

        # Measure inference time
        torch.cuda.synchronize()
        start_time = time.time()

        with torch.no_grad():
            output = model.infer(input_tensor)

        torch.cuda.synchronize()
        inference_time = time.time() - start_time
        inference_times.append(inference_time)

        print(f"  Inference time: {inference_time*1000:.1f}ms")

        # Save results
        img_name = img_path.stem
        img_output_dir = output_dir / img_name
        img_output_dir.mkdir(exist_ok=True)

        # Save depth map
        depth = output["depth"].cpu().numpy()
        depth_valid = depth[np.isfinite(depth)]
        if len(depth_valid) > 0:
            depth_min, depth_max = depth_valid.min(), np.percentile(depth_valid, 98)
            depth_normalized = np.clip((depth - depth_min) / (depth_max - depth_min + 1e-8), 0, 1)
        else:
            depth_normalized = np.zeros_like(depth)
        depth_colored = cv2.applyColorMap((depth_normalized * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        cv2.imwrite(str(img_output_dir / "depth.png"), depth_colored)

        # Save normal map
        if "normal" in output and output["normal"] is not None:
            normal = output["normal"].cpu().numpy()
            normal_vis = ((normal + 1) / 2 * 255).astype(np.uint8)
            normal_vis = cv2.cvtColor(normal_vis, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(img_output_dir / "normal.png"), normal_vis)

        # Save mask
        mask = output["mask"].cpu().numpy()
        cv2.imwrite(str(img_output_dir / "mask.png"), (mask * 255).astype(np.uint8))

        # Save original image (resized version)
        cv2.imwrite(str(img_output_dir / "input.png"), cv2.cvtColor(input_image_resized, cv2.COLOR_RGB2BGR))

        # Calculate depth range
        depth_range_min = float(depth_valid.min()) if len(depth_valid) > 0 else 0
        depth_range_max = float(depth_valid.max()) if len(depth_valid) > 0 else 0

        # Record results
        result = {
            "image": img_path.name,
            "original_resolution": f"{original_w}x{original_h}",
            "processed_resolution": f"{new_w}x{new_h}",
            "inference_time_ms": round(inference_time * 1000, 1),
            "depth_range_m": [round(depth_range_min, 2), round(depth_range_max, 2)],
            "output_files": ["depth.png", "normal.png", "mask.png", "input.png"]
        }
        results.append(result)
        print(f"  Depth range: {depth_range_min:.2f}m ~ {depth_range_max:.2f}m")
        print(f"  Saved: {img_output_dir}")
        print()

    # Print statistics
    print("=" * 60)
    print("Test Results Summary")
    print("=" * 60)
    print(f"Model loading time: {load_time:.2f}s")
    print(f"Number of test images: {len(image_files)}")
    print(f"Average inference time: {np.mean(inference_times)*1000:.1f}ms")
    print(f"Minimum inference time: {np.min(inference_times)*1000:.1f}ms")
    print(f"Maximum inference time: {np.max(inference_times)*1000:.1f}ms")
    print()

    # Save results JSON
    summary = {
        "model": "moge-2-vitl-normal",
        "device": str(device),
        "pytorch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "model_load_time_sec": round(load_time, 2),
        "average_inference_time_ms": round(np.mean(inference_times) * 1000, 1),
        "min_inference_time_ms": round(np.min(inference_times) * 1000, 1),
        "max_inference_time_ms": round(np.max(inference_times) * 1000, 1),
        "results": results
    }

    with open(output_dir / "test_summary.json", 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"Results saved: {output_dir / 'test_summary.json'}")
    print("Test complete!")

if __name__ == "__main__":
    main()
