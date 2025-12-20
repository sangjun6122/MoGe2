"""
MoGe-2 3D Visualization Script
GT와 Predicted Height Map을 3D surface로 시각화
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib
matplotlib.use('Agg')


def load_depth_vis_to_height(vis_path, invert=True):
    """Load colorized depth visualization and convert to height values"""
    img = cv2.imread(str(vis_path))
    if img is None:
        return None
    # Convert to grayscale (approximate depth from colormap)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if invert:
        gray = 255.0 - gray  # Invert so higher values = higher height
    return gray


def create_3d_comparison(sample_idx, gt_dir, pred_dir, output_path, step_name, downsample=4):
    """Create 3D surface comparison figure"""
    sample_name = f"{sample_idx:04d}"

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

    # Load depth visualizations
    gt_height = load_depth_vis_to_height(gt_sample_dir / 'depth_vis.png')
    pred_height = load_depth_vis_to_height(pred_sample_dir / 'depth_vis.png')

    if gt_height is None or pred_height is None:
        print(f"Depth vis not found for sample {sample_name}")
        return False

    # Resize pred to match gt if needed
    if pred_height.shape != gt_height.shape:
        pred_height = cv2.resize(pred_height, (gt_height.shape[1], gt_height.shape[0]))

    # Downsample for faster rendering
    gt_ds = gt_height[::downsample, ::downsample]
    pred_ds = pred_height[::downsample, ::downsample]

    # Create meshgrid
    h, w = gt_ds.shape
    x = np.arange(w)
    y = np.arange(h)
    X, Y = np.meshgrid(x, y)

    # Create figure
    fig = plt.figure(figsize=(16, 12))
    fig.suptitle(f'MoGe-2 {step_name} - Sample {sample_name} (3D View)', fontsize=14, fontweight='bold')

    # Input image
    ax1 = fig.add_subplot(2, 2, 1)
    ax1.imshow(input_img)
    ax1.set_title('Input Image', fontsize=12)
    ax1.axis('off')

    # GT 3D surface
    ax2 = fig.add_subplot(2, 2, 2, projection='3d')
    surf1 = ax2.plot_surface(X, Y, gt_ds, cmap='viridis', linewidth=0, antialiased=True, alpha=0.9)
    ax2.set_title('GT Height Map (3D)', fontsize=12)
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.set_zlabel('Height')
    ax2.view_init(elev=45, azim=45)

    # Predicted 3D surface
    ax3 = fig.add_subplot(2, 2, 3, projection='3d')
    surf2 = ax3.plot_surface(X, Y, pred_ds, cmap='viridis', linewidth=0, antialiased=True, alpha=0.9)
    ax3.set_title('Predicted Height Map (3D)', fontsize=12)
    ax3.set_xlabel('X')
    ax3.set_ylabel('Y')
    ax3.set_zlabel('Height')
    ax3.view_init(elev=45, azim=45)

    # Error surface
    error_ds = np.abs(gt_ds - pred_ds)
    ax4 = fig.add_subplot(2, 2, 4, projection='3d')
    surf3 = ax4.plot_surface(X, Y, error_ds, cmap='hot', linewidth=0, antialiased=True, alpha=0.9)
    ax4.set_title('Absolute Error (3D)', fontsize=12)
    ax4.set_xlabel('X')
    ax4.set_ylabel('Y')
    ax4.set_zlabel('Error')
    ax4.view_init(elev=45, azim=45)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    return True


def create_side_by_side_3d(sample_idx, gt_dir, pred_dir, output_path, step_name, downsample=4):
    """Create side-by-side 3D comparison from same viewpoint"""
    sample_name = f"{sample_idx:04d}"

    gt_sample_dir = Path(gt_dir) / sample_name
    pred_sample_dir = Path(pred_dir) / sample_name

    # Load depth visualizations
    gt_height = load_depth_vis_to_height(gt_sample_dir / 'depth_vis.png')
    pred_height = load_depth_vis_to_height(pred_sample_dir / 'depth_vis.png')

    if gt_height is None or pred_height is None:
        return False

    if pred_height.shape != gt_height.shape:
        pred_height = cv2.resize(pred_height, (gt_height.shape[1], gt_height.shape[0]))

    # Downsample
    gt_ds = gt_height[::downsample, ::downsample]
    pred_ds = pred_height[::downsample, ::downsample]

    h, w = gt_ds.shape
    x = np.arange(w)
    y = np.arange(h)
    X, Y = np.meshgrid(x, y)

    # Create figure with two 3D plots side by side
    fig = plt.figure(figsize=(16, 7))
    fig.suptitle(f'MoGe-2 {step_name} - Sample {sample_name}', fontsize=14, fontweight='bold')

    # GT
    ax1 = fig.add_subplot(1, 2, 1, projection='3d')
    ax1.plot_surface(X, Y, gt_ds, cmap='viridis', linewidth=0, antialiased=True)
    ax1.set_title('GT Height Map', fontsize=12)
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('Height')
    ax1.view_init(elev=35, azim=45)

    # Predicted
    ax2 = fig.add_subplot(1, 2, 2, projection='3d')
    ax2.plot_surface(X, Y, pred_ds, cmap='viridis', linewidth=0, antialiased=True)
    ax2.set_title('Predicted Height Map', fontsize=12)
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.set_zlabel('Height')
    ax2.view_init(elev=35, azim=45)

    # Match z-axis limits
    z_min = min(gt_ds.min(), pred_ds.min())
    z_max = max(gt_ds.max(), pred_ds.max())
    ax1.set_zlim(z_min, z_max)
    ax2.set_zlim(z_min, z_max)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    return True


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--vis-dir', type=str, default='workspace/microscopy_v2/vis')
    parser.add_argument('--step', type=str, default='latest')
    parser.add_argument('--output-dir', type=str, default='workspace/microscopy_v2/summary_3d')
    parser.add_argument('--num-samples', type=int, default=5)
    parser.add_argument('--downsample', type=int, default=4)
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
    print(f"Output dir: {output_dir}")

    # Find available samples
    sample_dirs = sorted([d.name for d in gt_dir.iterdir() if d.is_dir()])
    samples = [int(s) for s in sample_dirs[:args.num_samples]]

    print(f"Creating 3D visualizations for {len(samples)} samples...")

    for idx in samples:
        # 2x2 grid with 3D plots
        output_path = output_dir / f'{step_name}_sample_{idx:04d}_3d.png'
        success = create_3d_comparison(idx, gt_dir, pred_dir, output_path, step_name, args.downsample)
        if success:
            print(f"  Created: {output_path}")

        # Side by side comparison
        output_path2 = output_dir / f'{step_name}_sample_{idx:04d}_side.png'
        success2 = create_side_by_side_3d(idx, gt_dir, pred_dir, output_path2, step_name, args.downsample)
        if success2:
            print(f"  Created: {output_path2}")

    print(f"\nDone! 3D visualizations saved to {output_dir}")


if __name__ == '__main__':
    main()
