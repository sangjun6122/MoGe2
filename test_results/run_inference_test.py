#!/usr/bin/env python3
"""
MoGe-2 모델 추론 테스트 스크립트
- 여러 이미지에 대한 추론 실행
- 추론 시간 측정
- 결과 저장 (depth map, normal map, point cloud)
"""

import os
import sys
import time
import json
import cv2
import torch
import numpy as np
from pathlib import Path

# MoGe 모듈 경로 추가
sys.path.insert(0, str(Path(__file__).parent.parent))

from moge.model.v2 import MoGeModel

def main():
    # 설정
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_dir = Path(__file__).parent / "input_samples"
    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(exist_ok=True)

    print("=" * 60)
    print("MoGe-2 추론 테스트")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    print()

    # 모델 로드
    print("모델 로딩 중...")
    load_start = time.time()
    model = MoGeModel.from_pretrained("Ruicheng/moge-2-vitl-normal").to(device)
    model.eval()
    load_time = time.time() - load_start
    print(f"모델 로딩 완료: {load_time:.2f}초")
    print()

    # 테스트 이미지 목록
    image_files = sorted(input_dir.glob("*.jpg")) + sorted(input_dir.glob("*.png"))
    print(f"테스트 이미지: {len(image_files)}개")
    print()

    results = []
    inference_times = []

    # 워밍업 (첫 추론은 느릴 수 있음)
    print("GPU 워밍업 중...")
    if image_files:
        warmup_img = cv2.cvtColor(cv2.imread(str(image_files[0])), cv2.COLOR_BGR2RGB)
        warmup_tensor = torch.tensor(warmup_img / 255, dtype=torch.float32, device=device).permute(2, 0, 1)
        with torch.no_grad():
            _ = model.infer(warmup_tensor)
        torch.cuda.synchronize()
    print("워밍업 완료")
    print()

    # 각 이미지에 대해 추론 실행
    for img_path in image_files:
        print(f"처리 중: {img_path.name}")

        # 이미지 로드
        input_image = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
        h, w = input_image.shape[:2]
        print(f"  해상도: {w} x {h}")

        # 텐서 변환
        input_tensor = torch.tensor(input_image / 255, dtype=torch.float32, device=device).permute(2, 0, 1)

        # 추론 시간 측정
        torch.cuda.synchronize()
        start_time = time.time()

        with torch.no_grad():
            output = model.infer(input_tensor)

        torch.cuda.synchronize()
        inference_time = time.time() - start_time
        inference_times.append(inference_time)

        print(f"  추론 시간: {inference_time*1000:.1f}ms")

        # 결과 저장
        img_name = img_path.stem
        img_output_dir = output_dir / img_name
        img_output_dir.mkdir(exist_ok=True)

        # Depth map 저장 (시각화)
        depth = output["depth"].cpu().numpy()
        depth_normalized = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
        depth_colored = cv2.applyColorMap((depth_normalized * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        cv2.imwrite(str(img_output_dir / "depth.png"), depth_colored)

        # Normal map 저장
        if "normal" in output and output["normal"] is not None:
            normal = output["normal"].cpu().numpy()
            normal_vis = ((normal + 1) / 2 * 255).astype(np.uint8)
            normal_vis = cv2.cvtColor(normal_vis, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(img_output_dir / "normal.png"), normal_vis)

        # Mask 저장
        mask = output["mask"].cpu().numpy()
        cv2.imwrite(str(img_output_dir / "mask.png"), (mask * 255).astype(np.uint8))

        # 원본 이미지 복사
        cv2.imwrite(str(img_output_dir / "input.png"), cv2.cvtColor(input_image, cv2.COLOR_RGB2BGR))

        # Point cloud 저장 (PLY 형식)
        points = output["points"].cpu().numpy()
        mask_flat = mask.flatten() > 0.5
        points_flat = points.reshape(-1, 3)[mask_flat]
        colors_flat = input_image.reshape(-1, 3)[mask_flat]

        # PLY 파일 작성
        ply_path = img_output_dir / "pointcloud.ply"
        with open(ply_path, 'w') as f:
            f.write("ply\n")
            f.write("format ascii 1.0\n")
            f.write(f"element vertex {len(points_flat)}\n")
            f.write("property float x\n")
            f.write("property float y\n")
            f.write("property float z\n")
            f.write("property uchar red\n")
            f.write("property uchar green\n")
            f.write("property uchar blue\n")
            f.write("end_header\n")
            for pt, col in zip(points_flat, colors_flat):
                f.write(f"{pt[0]:.6f} {pt[1]:.6f} {pt[2]:.6f} {col[0]} {col[1]} {col[2]}\n")

        # 결과 기록
        result = {
            "image": img_path.name,
            "resolution": f"{w}x{h}",
            "inference_time_ms": round(inference_time * 1000, 1),
            "depth_range": [float(depth.min()), float(depth.max())],
            "output_files": ["depth.png", "normal.png", "mask.png", "input.png", "pointcloud.ply"]
        }
        results.append(result)
        print(f"  저장 완료: {img_output_dir}")
        print()

    # 통계 출력
    print("=" * 60)
    print("테스트 결과 요약")
    print("=" * 60)
    print(f"모델 로딩 시간: {load_time:.2f}초")
    print(f"테스트 이미지 수: {len(image_files)}")
    print(f"평균 추론 시간: {np.mean(inference_times)*1000:.1f}ms")
    print(f"최소 추론 시간: {np.min(inference_times)*1000:.1f}ms")
    print(f"최대 추론 시간: {np.max(inference_times)*1000:.1f}ms")
    print()

    # 결과 JSON 저장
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

    print(f"결과 저장 완료: {output_dir / 'test_summary.json'}")
    print("테스트 완료!")

if __name__ == "__main__":
    main()
