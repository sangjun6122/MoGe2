"""
MoGe-2 3D Visualization - Red/Blue Height Map
적색(높음) / 청색(낮음) 컬러맵으로 시각화
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import cv2
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib
matplotlib.use('Agg')
from matplotlib.colors import LinearSegmentedColormap


def load_depth_vis_to_height(vis_path, invert=True):
    """Load colorized depth visualization and convert to height values"""
    img = cv2.imread(str(vis_path))
    if img is None:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if invert:
        gray = 255.0 - gray
    return gray


# Red-Blue colormap (Blue=low, Red=high)
colors_rb = [(0, 0, 1), (0, 0.5, 1), (0, 1, 1), (0.5, 1, 0.5), (1, 1, 0), (1, 0.5, 0), (1, 0, 0)]
cmap_redblue = LinearSegmentedColormap.from_list('RedBlue', colors_rb)

# Simple Blue to Red
colors_simple = [(0, 0, 1), (1, 0, 0)]
cmap_simple = LinearSegmentedColormap.from_list('BlueRed', colors_simple)


def create_redblue_3d(sample_idx, gt_dir, pred_dir, output_path, step_name, downsample=2):
    """Create 3D surface with Red/Blue colormap"""
    sample_name = f"{sample_idx:04d}"

    gt_sample_dir = Path(gt_dir) / sample_name
    pred_sample_dir = Path(pred_dir) / sample_name

    # Load input image
    img_path = gt_sample_dir / 'image.jpg'
    if not img_path.exists():
        img_path = pred_sample_dir / 'image.jpg'
    if not img_path.exists():
        return False

    input_img = cv2.imread(str(img_path))
    input_img = cv2.cvtColor(input_img, cv2.COLOR_BGR2RGB)

    # Load depth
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

    # Normalize for colormap
    vmin = min(gt_ds.min(), pred_ds.min())
    vmax = max(gt_ds.max(), pred_ds.max())

    # Create figure
    fig = plt.figure(figsize=(16, 12))
    fig.suptitle(f'MoGe-2 {step_name} - Sample {sample_name}\nRed=High, Blue=Low', fontsize=14, fontweight='bold')

    # Input image
    ax1 = fig.add_subplot(2, 2, 1)
    ax1.imshow(input_img)
    ax1.set_title('Input Image', fontsize=12)
    ax1.axis('off')

    # GT 3D
    ax2 = fig.add_subplot(2, 2, 2, projection='3d')
    surf1 = ax2.plot_surface(X, Y, gt_ds, facecolors=plt.cm.coolwarm((gt_ds - vmin) / (vmax - vmin)),
                              linewidth=0, antialiased=True, shade=True)
    ax2.set_title('GT Height Map (3D)', fontsize=12)
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.set_zlabel('Height')
    ax2.view_init(elev=45, azim=45)
    ax2.set_zlim(vmin, vmax)

    # Predicted 3D
    ax3 = fig.add_subplot(2, 2, 3, projection='3d')
    surf2 = ax3.plot_surface(X, Y, pred_ds, facecolors=plt.cm.coolwarm((pred_ds - vmin) / (vmax - vmin)),
                              linewidth=0, antialiased=True, shade=True)
    ax3.set_title('Predicted Height Map (3D)', fontsize=12)
    ax3.set_xlabel('X')
    ax3.set_ylabel('Y')
    ax3.set_zlabel('Height')
    ax3.view_init(elev=45, azim=45)
    ax3.set_zlim(vmin, vmax)

    # 2D Height Maps comparison
    ax4 = fig.add_subplot(2, 2, 4)
    # Side by side 2D
    combined = np.hstack([gt_ds, np.ones((h, 10)) * vmin, pred_ds])
    im = ax4.imshow(combined, cmap='coolwarm', vmin=vmin, vmax=vmax)
    ax4.set_title('2D Height Map: GT (left) vs Predicted (right)', fontsize=12)
    ax4.axis('off')
    plt.colorbar(im, ax=ax4, fraction=0.046, pad=0.04, label='Height')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    return True


def create_sidebyside_redblue(sample_idx, gt_dir, pred_dir, output_path, step_name, downsample=2):
    """Create side-by-side 3D with Red/Blue colormap"""
    sample_name = f"{sample_idx:04d}"

    gt_sample_dir = Path(gt_dir) / sample_name
    pred_sample_dir = Path(pred_dir) / sample_name

    gt_height = load_depth_vis_to_height(gt_sample_dir / 'depth_vis.png')
    pred_height = load_depth_vis_to_height(pred_sample_dir / 'depth_vis.png')

    if gt_height is None or pred_height is None:
        return False

    if pred_height.shape != gt_height.shape:
        pred_height = cv2.resize(pred_height, (gt_height.shape[1], gt_height.shape[0]))

    gt_ds = gt_height[::downsample, ::downsample]
    pred_ds = pred_height[::downsample, ::downsample]

    h, w = gt_ds.shape
    x = np.arange(w)
    y = np.arange(h)
    X, Y = np.meshgrid(x, y)

    vmin = min(gt_ds.min(), pred_ds.min())
    vmax = max(gt_ds.max(), pred_ds.max())

    fig = plt.figure(figsize=(16, 7))
    fig.suptitle(f'MoGe-2 {step_name} - Sample {sample_name} (Red=High, Blue=Low)', fontsize=14, fontweight='bold')

    # GT
    ax1 = fig.add_subplot(1, 2, 1, projection='3d')
    ax1.plot_surface(X, Y, gt_ds, facecolors=plt.cm.coolwarm((gt_ds - vmin) / (vmax - vmin)),
                     linewidth=0, antialiased=True, shade=True)
    ax1.set_title('GT Height Map', fontsize=12)
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('Height')
    ax1.view_init(elev=35, azim=45)
    ax1.set_zlim(vmin, vmax)

    # Predicted
    ax2 = fig.add_subplot(1, 2, 2, projection='3d')
    ax2.plot_surface(X, Y, pred_ds, facecolors=plt.cm.coolwarm((pred_ds - vmin) / (vmax - vmin)),
                     linewidth=0, antialiased=True, shade=True)
    ax2.set_title('Predicted Height Map', fontsize=12)
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.set_zlabel('Height')
    ax2.view_init(elev=35, azim=45)
    ax2.set_zlim(vmin, vmax)

    # Add colorbar
    sm = plt.cm.ScalarMappable(cmap='coolwarm', norm=plt.Normalize(vmin=vmin, vmax=vmax))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=[ax1, ax2], shrink=0.6, aspect=20, pad=0.1)
    cbar.set_label('Height', fontsize=10)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    return True


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--vis-dir', type=str, default='workspace/microscopy_v2/vis')
    parser.add_argument('--step', type=str, default='latest')
    parser.add_argument('--output-dir', type=str, default='workspace/microscopy_v2/summary_redblue')
    parser.add_argument('--num-samples', type=int, default=5)
    parser.add_argument('--downsample', type=int, default=2)
    args = parser.parse_args()

    vis_dir = Path(args.vis_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    gt_dir = vis_dir / 'gt'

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

    sample_dirs = sorted([d.name for d in gt_dir.iterdir() if d.is_dir()])
    samples = [int(s) for s in sample_dirs[:args.num_samples]]

    print(f"Creating Red/Blue visualizations for {len(samples)} samples...")

    for idx in samples:
        output_path = output_dir / f'{step_name}_sample_{idx:04d}_redblue.png'
        success = create_redblue_3d(idx, gt_dir, pred_dir, output_path, step_name, args.downsample)
        if success:
            print(f"  Created: {output_path}")

        output_path2 = output_dir / f'{step_name}_sample_{idx:04d}_side_rb.png'
        success2 = create_sidebyside_redblue(idx, gt_dir, pred_dir, output_path2, step_name, args.downsample)
        if success2:
            print(f"  Created: {output_path2}")

    print(f"\nDone!")


if __name__ == '__main__':
    main()
