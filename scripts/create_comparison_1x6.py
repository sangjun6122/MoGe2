"""
MoGe-2 Comparison Visualization - 1x6 Layout
Input Image (상/중/하 모노), GT Height Map, Predicted Height Map, Absolute Error
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')


def load_depth_vis_to_height(vis_path, invert=True):
    """Load colorized depth visualization and convert to height values"""
    img = cv2.imread(str(vis_path))
    if img is None:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if invert:
        gray = 255.0 - gray
    return gray


def apply_jet_colormap(data, vmin=None, vmax=None):
    """Apply jet colormap to data"""
    if vmin is None:
        vmin = data.min()
    if vmax is None:
        vmax = data.max()
    normalized = np.clip((data - vmin) / (vmax - vmin + 1e-8) * 255, 0, 255).astype(np.uint8)
    colored = cv2.applyColorMap(normalized, cv2.COLORMAP_JET)
    return cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)


def apply_hot_colormap(data, vmin=None, vmax=None):
    """Apply hot colormap to data"""
    if vmin is None:
        vmin = data.min()
    if vmax is None:
        vmax = data.max()
    normalized = np.clip((data - vmin) / (vmax - vmin + 1e-8) * 255, 0, 255).astype(np.uint8)
    colored = cv2.applyColorMap(normalized, cv2.COLORMAP_HOT)
    return cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)


def split_rgb_channels(img):
    """Split RGB image into R, G, B channels"""
    r = img[:, :, 0]
    g = img[:, :, 1]
    b = img[:, :, 2]
    return r, g, b


def create_1x6_comparison(sample_idx, gt_dir, pred_dir, output_path, step_name, max_depth=100.0):
    """Create 1x6 comparison figure with top/mid/bottom mono images"""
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
    input_rgb = cv2.cvtColor(input_img, cv2.COLOR_BGR2RGB)

    # Split into R, G, B channels
    r_ch, g_ch, b_ch = split_rgb_channels(input_rgb)

    # Load depth visualizations
    gt_height = load_depth_vis_to_height(gt_sample_dir / 'depth_vis.png')
    pred_height = load_depth_vis_to_height(pred_sample_dir / 'depth_vis.png')

    if gt_height is None or pred_height is None:
        print(f"Depth vis not found for sample {sample_name}")
        return False

    # Resize pred to match gt if needed
    if pred_height.shape != gt_height.shape:
        pred_height = cv2.resize(pred_height, (gt_height.shape[1], gt_height.shape[0]))

    # Scale to μm
    gt_um = gt_height / 255.0 * max_depth
    pred_um = pred_height / 255.0 * max_depth

    # Calculate metrics
    valid_mask = gt_um > 0.1
    gt_valid = gt_um[valid_mask]
    pred_valid = pred_um[valid_mask]

    # Scale alignment
    scale = np.median(gt_valid) / (np.median(pred_valid) + 1e-8)
    pred_aligned = pred_um * scale
    pred_aligned_valid = pred_aligned[valid_mask]

    # Metrics
    thresh = np.maximum(pred_aligned_valid / (gt_valid + 1e-8), gt_valid / (pred_aligned_valid + 1e-8))
    d1 = (thresh < 1.25).mean()
    d2 = (thresh < 1.25 ** 2).mean()
    d3 = (thresh < 1.25 ** 3).mean()

    abs_error = np.abs(pred_aligned - gt_um)
    rmse = np.sqrt(((pred_aligned_valid - gt_valid) ** 2).mean())
    abs_rel = (np.abs(pred_aligned_valid - gt_valid) / (gt_valid + 1e-8)).mean()

    # Common min/max for colormaps
    vmin = min(gt_um.min(), pred_aligned.min())
    vmax = max(gt_um.max(), pred_aligned.max())

    # Apply colormaps
    gt_colored = apply_jet_colormap(gt_um, vmin, vmax)
    pred_colored = apply_jet_colormap(pred_aligned, vmin, vmax)
    error_colored = apply_hot_colormap(abs_error, 0, abs_error.max())

    # Create 1x6 figure
    fig, axes = plt.subplots(1, 6, figsize=(24, 4))

    # Title with metrics
    fig.suptitle(f'{sample_name}    d1: {d1:.4f}  d2: {d2:.4f}  d3: {d3:.4f}    RMSE: {rmse:.3f} μm',
                 fontsize=14, fontweight='bold')

    # Input Image - R channel (mono)
    axes[0].imshow(r_ch, cmap='gray')
    axes[0].set_title('Input (R)', fontsize=10)
    axes[0].axis('off')

    # Input Image - G channel (mono)
    axes[1].imshow(g_ch, cmap='gray')
    axes[1].set_title('Input (G)', fontsize=10)
    axes[1].axis('off')

    # Input Image - B channel (mono)
    axes[2].imshow(b_ch, cmap='gray')
    axes[2].set_title('Input (B)', fontsize=10)
    axes[2].axis('off')

    # GT Height Map
    axes[3].imshow(gt_colored)
    axes[3].set_title(f'GT Height Map\n({gt_um.min():.1f}~{gt_um.max():.1f} μm)', fontsize=10)
    axes[3].axis('off')

    # Predicted Height Map
    axes[4].imshow(pred_colored)
    axes[4].set_title(f'Predicted Height Map\n({pred_aligned.min():.1f}~{pred_aligned.max():.1f} μm)', fontsize=10)
    axes[4].axis('off')

    # Absolute Error
    axes[5].imshow(error_colored)
    axes[5].set_title(f'Absolute Error\n(abs_rel: {abs_rel:.4f})', fontsize=10)
    axes[5].axis('off')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"  {sample_name}: d1={d1:.4f}, RMSE={rmse:.3f} μm")
    return True


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--vis-dir', type=str, default='workspace/microscopy_v2/vis')
    parser.add_argument('--step', type=str, default='latest')
    parser.add_argument('--output-dir', type=str, default='workspace/microscopy_v2/comparison_1x6')
    parser.add_argument('--num-samples', type=int, default=10)
    parser.add_argument('--max-depth', type=float, default=100.0)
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
    print()

    sample_dirs = sorted([d.name for d in gt_dir.iterdir() if d.is_dir()])
    samples = [int(s) for s in sample_dirs[:args.num_samples]]

    print(f"Creating 1x6 comparison visualizations for {len(samples)} samples...")
    print()

    for idx in samples:
        output_path = output_dir / f'{step_name}_{idx:04d}_comparison.png'
        create_1x6_comparison(idx, gt_dir, pred_dir, output_path, step_name, args.max_depth)

    print(f"\nDone! Visualizations saved to {output_dir}")


if __name__ == '__main__':
    main()
