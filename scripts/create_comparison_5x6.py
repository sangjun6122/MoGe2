"""
MoGe-2 Comparison Visualization - 5x6 Grid Layout
5 samples x 6 columns (R, G, B, GT Height Map, Predicted Height Map, Absolute Error)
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


def load_sample_data(sample_idx, gt_dir, pred_dir, max_depth=100.0):
    """Load and process data for a single sample"""
    sample_name = f"{sample_idx:04d}"

    gt_sample_dir = Path(gt_dir) / sample_name
    pred_sample_dir = Path(pred_dir) / sample_name

    # Load input image
    img_path = gt_sample_dir / 'image.jpg'
    if not img_path.exists():
        img_path = pred_sample_dir / 'image.jpg'
    if not img_path.exists():
        return None

    input_img = cv2.imread(str(img_path))
    input_rgb = cv2.cvtColor(input_img, cv2.COLOR_BGR2RGB)

    # Split into R, G, B channels
    r_ch, g_ch, b_ch = split_rgb_channels(input_rgb)

    # Load depth visualizations
    gt_height = load_depth_vis_to_height(gt_sample_dir / 'depth_vis.png')
    pred_height = load_depth_vis_to_height(pred_sample_dir / 'depth_vis.png')

    if gt_height is None or pred_height is None:
        return None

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

    return {
        'sample_name': sample_name,
        'r_ch': r_ch,
        'g_ch': g_ch,
        'b_ch': b_ch,
        'gt_um': gt_um,
        'pred_aligned': pred_aligned,
        'abs_error': abs_error,
        'd1': d1,
        'd2': d2,
        'd3': d3,
        'rmse': rmse,
        'abs_rel': abs_rel
    }


def create_5x6_grid(samples_data, output_path, step_name):
    """Create 5x6 grid comparison figure"""
    num_samples = len(samples_data)

    # Find global min/max for consistent colormaps
    all_gt = np.concatenate([s['gt_um'].flatten() for s in samples_data])
    all_pred = np.concatenate([s['pred_aligned'].flatten() for s in samples_data])
    vmin = min(all_gt.min(), all_pred.min())
    vmax = max(all_gt.max(), all_pred.max())

    all_errors = np.concatenate([s['abs_error'].flatten() for s in samples_data])
    error_max = np.percentile(all_errors, 99)  # Use 99th percentile to avoid outliers

    # Create figure
    fig, axes = plt.subplots(num_samples, 6, figsize=(24, 4 * num_samples))

    # Calculate average metrics
    avg_d1 = np.mean([s['d1'] for s in samples_data])
    avg_rmse = np.mean([s['rmse'] for s in samples_data])

    fig.suptitle(f'{step_name}    Avg d1: {avg_d1:.4f}    Avg RMSE: {avg_rmse:.3f} μm',
                 fontsize=16, fontweight='bold', y=0.995)

    # Column headers (only on first row)
    col_titles = ['Input (Top)', 'Input (Middle)', 'Input (Bottom)', 'GT Height Map', 'Predicted Height Map', 'Absolute Error']

    for row_idx, data in enumerate(samples_data):
        # Apply colormaps
        gt_colored = apply_jet_colormap(data['gt_um'], vmin, vmax)
        pred_colored = apply_jet_colormap(data['pred_aligned'], vmin, vmax)
        error_colored = apply_hot_colormap(data['abs_error'], 0, error_max)

        # Row images
        images = [data['r_ch'], data['g_ch'], data['b_ch'], gt_colored, pred_colored, error_colored]
        cmaps = ['gray', 'gray', 'gray', None, None, None]

        for col_idx, (img, cmap) in enumerate(zip(images, cmaps)):
            ax = axes[row_idx, col_idx]

            if cmap:
                ax.imshow(img, cmap=cmap)
            else:
                ax.imshow(img)

            ax.axis('off')

            # Column titles on first row
            if row_idx == 0:
                ax.set_title(col_titles[col_idx], fontsize=11, fontweight='bold')

            # Row label on first column
            if col_idx == 0:
                ax.text(-0.1, 0.5, f"{data['sample_name']}\nd1: {data['d1']:.3f}\nRMSE: {data['rmse']:.2f}μm",
                       transform=ax.transAxes, fontsize=9, verticalalignment='center',
                       fontweight='bold', ha='right')

            # Add value annotations on GT, Predicted, and Absolute Error (columns 3, 4, 5)
            if col_idx == 3:  # GT Height Map
                label = f"{data['gt_um'].min():.1f}~{data['gt_um'].max():.1f}μm"
                ax.text(0.98, 0.98, label, transform=ax.transAxes, fontsize=8,
                       verticalalignment='top', horizontalalignment='right',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9, edgecolor='none'))
            elif col_idx == 4:  # Predicted Height Map
                label = f"{data['pred_aligned'].min():.1f}~{data['pred_aligned'].max():.1f}μm"
                ax.text(0.98, 0.98, label, transform=ax.transAxes, fontsize=8,
                       verticalalignment='top', horizontalalignment='right',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9, edgecolor='none'))
            elif col_idx == 5:  # Absolute Error
                label = f"abs_rel: {data['abs_rel']:.4f}"
                ax.text(0.98, 0.98, label, transform=ax.transAxes, fontsize=8,
                       verticalalignment='top', horizontalalignment='right',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9, edgecolor='none'))

    plt.subplots_adjust(top=0.95, bottom=0.02, left=0.08, right=0.98, wspace=0.02, hspace=0.02)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"Saved: {output_path}")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--vis-dir', type=str, default='workspace/microscopy_v2/vis')
    parser.add_argument('--step', type=str, default='latest')
    parser.add_argument('--output-dir', type=str, default='workspace/microscopy_v2/comparison_5x6')
    parser.add_argument('--num-samples', type=int, default=5)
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

    # Load all sample data
    sample_dirs = sorted([d.name for d in gt_dir.iterdir() if d.is_dir()])
    sample_indices = [int(s) for s in sample_dirs[:args.num_samples]]

    print(f"Loading {len(sample_indices)} samples...")
    samples_data = []
    for idx in sample_indices:
        data = load_sample_data(idx, gt_dir, pred_dir, args.max_depth)
        if data:
            samples_data.append(data)
            print(f"  {data['sample_name']}: d1={data['d1']:.4f}, RMSE={data['rmse']:.3f} μm")

    if not samples_data:
        print("No samples loaded!")
        return

    print(f"\nCreating {len(samples_data)}x6 grid visualization...")
    output_path = output_dir / f'{step_name}_5x6_grid.png'
    create_5x6_grid(samples_data, output_path, step_name)

    print(f"\nDone! Visualization saved to {output_path}")


if __name__ == '__main__':
    main()
