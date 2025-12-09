"""
현미경 데이터셋을 MoGe 형식으로 변환하는 스크립트

입력: DepthAnythingV2 형식
  - data/images/*.jpg (RGB 이미지)
  - data/depth/*.npy (Height Map)

출력: MoGe 형식
  - data/microscopy/.index.txt
  - data/microscopy/sample_xxx/
    - image.jpg
    - depth.png (16-bit log scale)
    - meta.json (intrinsics)
"""

import sys
import os
from pathlib import Path

# MoGe 모듈 경로 추가
sys.path.insert(0, str(Path(__file__).parent.parent))

import json
import numpy as np
from PIL import Image, PngImagePlugin
import cv2
from tqdm import tqdm
import shutil


def write_depth_moge(path, depth, max_range=1e5, compression_level=7):
    """
    MoGe 형식으로 depth 저장 (16-bit PNG, log scale)
    """
    mask_values = np.isfinite(depth)
    mask_nan = np.isnan(depth)
    mask_inf = np.isinf(depth)

    depth = depth.astype(np.float32)
    near = max(depth[mask_values].min(), 1e-5)
    far = max(near * 1.1, min(depth[mask_values].max(), near * max_range))

    # Log scale 변환
    depth_encoded = 1 + np.round(
        (np.log(np.nan_to_num(depth, nan=0).clip(near, far) / near) /
         np.log(far / near)).clip(0, 1) * 65533
    ).astype(np.uint16)

    depth_encoded[mask_nan] = 0
    depth_encoded[mask_inf] = 65535

    pil_image = Image.fromarray(depth_encoded)
    pnginfo = PngImagePlugin.PngInfo()
    pnginfo.add_text('near', str(near))
    pnginfo.add_text('far', str(far))
    pil_image.save(path, pnginfo=pnginfo, compress_level=compression_level)


def convert_dataset(
    src_dir: str,
    dst_dir: str,
    train_ratio: float = 0.9
):
    """
    DepthAnythingV2 형식에서 MoGe 형식으로 변환
    """
    src_path = Path(src_dir)
    dst_path = Path(dst_dir)

    # 이미지 파일 목록
    image_files = sorted(list((src_path / 'images').glob('*.jpg')))
    print(f"Found {len(image_files)} images")

    # 출력 디렉토리 생성
    dst_path.mkdir(parents=True, exist_ok=True)

    # 인덱스 파일 준비
    train_indices = []
    val_indices = []

    for i, img_path in enumerate(tqdm(image_files, desc="Converting")):
        # 샘플 이름
        sample_name = img_path.stem  # e.g., "1_0"
        sample_dir = dst_path / f"sample_{sample_name}"
        sample_dir.mkdir(parents=True, exist_ok=True)

        # 1. 이미지 복사
        dst_img_path = sample_dir / "image.jpg"
        shutil.copy(img_path, dst_img_path)

        # 2. Depth 변환 (npy -> MoGe PNG)
        depth_npy_path = src_path / 'depth' / f"{sample_name}.npy"
        if depth_npy_path.exists():
            depth = np.load(depth_npy_path)

            # Height Map을 depth로 변환 (이미 μm 단위)
            # MoGe는 카메라에서 물체까지의 거리를 사용하지만,
            # 현미경에서는 Height Map이므로 그대로 사용
            # 최소값을 0이 아닌 작은 양수로 설정 (log scale 때문)
            depth = depth.astype(np.float32)
            depth = np.maximum(depth, 0.1)  # 최소 0.1 μm

            dst_depth_path = sample_dir / "depth.png"
            write_depth_moge(dst_depth_path, depth)

        # 3. Meta 파일 생성 (intrinsics)
        # 현미경 이미지는 orthographic projection에 가까움
        # normalized intrinsics 사용 (fx, fy는 픽셀 단위 / 이미지 크기)
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]

        # 현미경의 경우 FOV가 매우 작음 (quasi-orthographic)
        # 가상의 intrinsics 설정
        fx = fy = 1.0  # normalized focal length
        cx = cy = 0.5  # normalized principal point (center)

        meta = {
            "intrinsics": [
                [fx, 0.0, cx],
                [0.0, fy, cy],
                [0.0, 0.0, 1.0]
            ],
            "image_size": [w, h],
            "depth_unit": "um",  # micrometer
            "source": "microscopy"
        }

        meta_path = sample_dir / "meta.json"
        with open(meta_path, 'w') as f:
            json.dump(meta, f, indent=2)

        # Train/Val 분리
        if i < len(image_files) * train_ratio:
            train_indices.append(f"sample_{sample_name}")
        else:
            val_indices.append(f"sample_{sample_name}")

    # 인덱스 파일 저장
    with open(dst_path / ".index.txt", 'w') as f:
        f.write('\n'.join(train_indices + val_indices))

    with open(dst_path / ".train.txt", 'w') as f:
        f.write('\n'.join(train_indices))

    with open(dst_path / ".val.txt", 'w') as f:
        f.write('\n'.join(val_indices))

    print(f"\nConversion complete!")
    print(f"  Train samples: {len(train_indices)}")
    print(f"  Val samples: {len(val_indices)}")
    print(f"  Output directory: {dst_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--src', type=str, default='/home/sangj/projects/DepthAnythingV2/data',
                        help='Source data directory (DepthAnythingV2 format)')
    parser.add_argument('--dst', type=str, default='/home/sangj/projects/MoGe/data/microscopy',
                        help='Destination data directory (MoGe format)')
    parser.add_argument('--train-ratio', type=float, default=0.9)

    args = parser.parse_args()

    convert_dataset(args.src, args.dst, args.train_ratio)
