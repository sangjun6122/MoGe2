"""
MoGe-2 Visualization Summary Script
Input Image, GT Height Map, Predicted Height Map, Absolute Error 정리
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')


def load_depth_from_exr(exr_path):
    """Load depth from EXR points file (z-channel)"""
    import OpenEXR
    import Imath

    exr_file = OpenEXR.InputFile(str(exr_path))
    header = exr_file.header()
    dw = header['dataWindow']
    size = (dw.max.x - dw.min.x + 1, dw.max.y - dw.min.y + 1)

    # Read Z channel
    pt = Imath.PixelType(Imath.PixelType.FLOAT)
    z_str = exr_file.channel('Z', pt)
    z = np.frombuffer(z_str, dtype=np.float32).reshape(size[1], size[0])

    return z


def load_depth_vis(vis_path):
    """Load colorized depth visualization"""
    img = cv2.imread(str(vis_path))
    if img is not None:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def create_comparison_figure(sample_idx, gt_dir, pred_dir, output_path, step_name):
    """Create a 2x2 comparison figure"""
    sample_name = f"{sample_idx:04d}"

    # Paths
    gt_sample_dir = Path(gt_dir) / sample_name
    pred_sample_dir = Path(pred_dir) / sample_name

    # Load input image
    img_path = gt_sample_dir / 'image.jpg'
    if not img_path.exists():
        img_path = pred_sample_dir / 'image.jpg'

    if not img_path.exists():
        print(f"Image not found for sample {sample_name}")
        return False

    input_img = cv2.imread(str(img_path))
    input_img = cv2.cvtColor(input_img, cv2.COLOR_BGR2RGB)

    # Load GT depth visualization
    gt_depth_vis = load_depth_vis(gt_sample_dir / 'depth_vis.png')

    # Load predicted depth visualization
    pred_depth_vis = load_depth_vis(pred_sample_dir / 'depth_vis.png')

    if gt_depth_vis is None or pred_depth_vis is None:
        print(f"Depth vis not found for sample {sample_name}")
        return False

    # Compute absolute error (from depth vis images - approximate)
    # Convert to grayscale for error computation
    gt_gray = cv2.cvtColor(gt_depth_vis, cv2.COLOR_RGB2GRAY).astype(np.float32)
    pred_gray = cv2.cvtColor(pred_depth_vis, cv2.COLOR_RGB2GRAY).astype(np.float32)

    # Resize if needed
    if pred_gray.shape != gt_gray.shape:
        pred_gray = cv2.resize(pred_gray, (gt_gray.shape[1], gt_gray.shape[0]))
        pred_depth_vis = cv2.resize(pred_depth_vis, (gt_depth_vis.shape[1], gt_depth_vis.shape[0]))

    abs_error = np.abs(gt_gray - pred_gray)

    # Create figure
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle(f'MoGe-2 {step_name} - Sample {sample_name}', fontsize=14, fontweight='bold')

    # Input image
    axes[0, 0].imshow(input_img)
    axes[0, 0].set_title('Input Image', fontsize=12)
    axes[0, 0].axis('off')

    # GT Height Map
    axes[0, 1].imshow(gt_depth_vis)
    axes[0, 1].set_title('GT Height Map', fontsize=12)
    axes[0, 1].axis('off')

    # Predicted Height Map
    axes[1, 0].imshow(pred_depth_vis)
    axes[1, 0].set_title('Predicted Height Map', fontsize=12)
    axes[1, 0].axis('off')

    # Absolute Error
    im = axes[1, 1].imshow(abs_error, cmap='hot', vmin=0, vmax=50)
    axes[1, 1].set_title('Absolute Error', fontsize=12)
    axes[1, 1].axis('off')
    plt.colorbar(im, ax=axes[1, 1], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    return True


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--vis-dir', type=str, default='workspace/microscopy_v2/vis')
    parser.add_argument('--step', type=str, default='latest')
    parser.add_argument('--output-dir', type=str, default='workspace/microscopy_v2/summary')
    parser.add_argument('--num-samples', type=int, default=5)
    args = parser.parse_args()

    vis_dir = Path(args.vis_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    gt_dir = vis_dir / 'gt'

    # Find step directories
    if args.step == 'latest':
        step_dirs = sorted([d for d in vis_dir.iterdir() if d.is_dir() and d.name.startswith('step_')])
        if not step_dirs:
            print("No step directories found")
            return
        pred_dir = step_dirs[-1]
        step_name = pred_dir.name
    else:
        pred_dir = vis_dir / f'step_{args.step}'
        step_name = f'step_{args.step}'

    print(f"Using step: {step_name}")
    print(f"GT dir: {gt_dir}")
    print(f"Pred dir: {pred_dir}")
    print(f"Output dir: {output_dir}")

    # Find available samples
    sample_dirs = sorted([d.name for d in gt_dir.iterdir() if d.is_dir()])
    samples = [int(s) for s in sample_dirs[:args.num_samples]]

    print(f"Creating visualizations for {len(samples)} samples...")

    for idx in samples:
        output_path = output_dir / f'{step_name}_sample_{idx:04d}.png'
        success = create_comparison_figure(idx, gt_dir, pred_dir, output_path, step_name)
        if success:
            print(f"  Created: {output_path}")

    print(f"\nDone! Visualizations saved to {output_dir}")


if __name__ == '__main__':
    main()
