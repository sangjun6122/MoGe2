"""
MoGe-2 Validation Set Evaluation - 10x6 Grid Layout
10 validation samples x 6 columns (R, G, B, GT Height Map, Predicted Height Map, Absolute Error)
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import cv2
import torch
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

from moge.model import import_model_class_by_version


def load_depth(path, max_depth=100.0):
    """Load depth map from PNG (16-bit)"""
    depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if depth is None:
        return None
    depth = depth.astype(np.float32) / 65535.0 * max_depth
    return depth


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


def evaluate_sample(model, sample_dir, max_depth=100.0, device='cuda'):
    """Evaluate a single sample"""
    sample_name = sample_dir.name

    # Load input image
    img_path = sample_dir / 'image.png'
    if not img_path.exists():
        img_path = sample_dir / 'image.jpg'
    if not img_path.exists():
        return None

    input_img = cv2.imread(str(img_path))
    input_rgb = cv2.cvtColor(input_img, cv2.COLOR_BGR2RGB)

    # Split into R, G, B channels
    r_ch = input_rgb[:, :, 0]
    g_ch = input_rgb[:, :, 1]
    b_ch = input_rgb[:, :, 2]

    # Load GT depth
    depth_path = sample_dir / 'depth.png'
    if not depth_path.exists():
        return None
    gt_depth = load_depth(depth_path, max_depth)
    if gt_depth is None:
        return None

    # Inference
    image = Image.open(img_path).convert('RGB')
    # Convert PIL image to tensor
    import torchvision.transforms.functional as TF
    image_tensor = TF.to_tensor(image).unsqueeze(0).to(device)  # (1, 3, H, W)

    with torch.no_grad():
        output = model.infer(image_tensor)
        pred_depth = output['depth'].squeeze(0).cpu().numpy()

    # Resize pred to match gt if needed
    if pred_depth.shape != gt_depth.shape:
        pred_depth = cv2.resize(pred_depth, (gt_depth.shape[1], gt_depth.shape[0]))

    # Calculate metrics
    valid_mask = (gt_depth > 0.1) & (gt_depth < max_depth)
    gt_valid = gt_depth[valid_mask]
    pred_valid = pred_depth[valid_mask]

    if len(gt_valid) < 100:
        return None

    # Scale alignment
    scale = np.median(gt_valid) / (np.median(pred_valid) + 1e-8)
    pred_aligned = pred_depth * scale
    pred_aligned_valid = pred_aligned[valid_mask]

    # Metrics
    thresh = np.maximum(pred_aligned_valid / (gt_valid + 1e-8), gt_valid / (pred_aligned_valid + 1e-8))
    d1 = (thresh < 1.25).mean()

    abs_error = np.abs(pred_aligned - gt_depth)
    rmse = np.sqrt(((pred_aligned_valid - gt_valid) ** 2).mean())
    abs_rel = (np.abs(pred_aligned_valid - gt_valid) / (gt_valid + 1e-8)).mean()

    return {
        'sample_name': sample_name,
        'r_ch': r_ch,
        'g_ch': g_ch,
        'b_ch': b_ch,
        'gt_depth': gt_depth,
        'pred_aligned': pred_aligned,
        'abs_error': abs_error,
        'd1': d1,
        'rmse': rmse,
        'abs_rel': abs_rel
    }


def create_10x6_grid(samples_data, output_path, title):
    """Create 10x6 grid comparison figure"""
    num_samples = len(samples_data)

    # Find global min/max for consistent colormaps
    all_gt = np.concatenate([s['gt_depth'].flatten() for s in samples_data])
    all_pred = np.concatenate([s['pred_aligned'].flatten() for s in samples_data])
    vmin = min(all_gt.min(), all_pred.min())
    vmax = max(all_gt.max(), all_pred.max())

    all_errors = np.concatenate([s['abs_error'].flatten() for s in samples_data])
    error_max = np.percentile(all_errors, 99)

    # Create figure
    fig, axes = plt.subplots(num_samples, 6, figsize=(24, 4 * num_samples))

    # Calculate average metrics
    avg_d1 = np.mean([s['d1'] for s in samples_data])
    avg_rmse = np.mean([s['rmse'] for s in samples_data])

    fig.suptitle(f'{title}    Avg d1: {avg_d1:.4f}    Avg RMSE: {avg_rmse:.3f} μm',
                 fontsize=16, fontweight='bold', y=0.995)

    # Column headers
    col_titles = ['Input (Top)', 'Input (Middle)', 'Input (Bottom)', 'GT Height Map', 'Predicted Height Map', 'Absolute Error']

    for row_idx, data in enumerate(samples_data):
        # Apply colormaps
        gt_colored = apply_jet_colormap(data['gt_depth'], vmin, vmax)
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

            # Add value annotations
            if col_idx == 3:  # GT Height Map
                label = f"{data['gt_depth'].min():.1f}~{data['gt_depth'].max():.1f}μm"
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
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--data-dir', type=str, default='data/microscopy')
    parser.add_argument('--index', type=str, default='.val.txt')
    parser.add_argument('--num-samples', type=int, default=10)
    parser.add_argument('--output', type=str, default='workspace/microscopy_v2/val_10x6_grid.png')
    parser.add_argument('--max-depth', type=float, default=100.0)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load model
    print(f"Loading model from {args.checkpoint}")
    MoGeModel = import_model_class_by_version('v1')
    model = MoGeModel.from_pretrained(args.checkpoint)
    model.to(device)
    model.eval()

    # Get step name from checkpoint path
    ckpt_path = Path(args.checkpoint)
    if ckpt_path.name.endswith('_ema.pt'):
        step_name = ckpt_path.stem.replace('_ema', '')
    else:
        step_name = ckpt_path.stem

    # Load data list
    data_dir = Path(args.data_dir)
    index_file = data_dir / args.index

    if index_file.exists():
        with open(index_file, 'r') as f:
            samples = [line.strip() for line in f if line.strip()]
    else:
        print(f"Index file not found: {index_file}")
        return

    print(f"Evaluating {len(samples)} validation samples...")

    # Evaluate ALL samples first
    all_samples_data = []
    for sample_name in samples:
        sample_dir = data_dir / sample_name
        data = evaluate_sample(model, sample_dir, args.max_depth, device)
        if data:
            all_samples_data.append(data)
            print(f"  {data['sample_name']}: d1={data['d1']:.4f}, RMSE={data['rmse']:.3f} μm")

    if not all_samples_data:
        print("No samples evaluated!")
        return

    # Sort by d1 (descending - best first) and take top N
    all_samples_data.sort(key=lambda x: x['d1'], reverse=True)
    samples_data = all_samples_data[:args.num_samples]

    print(f"\nTop {len(samples_data)} samples by d1 score:")

    # Create visualization
    print(f"\nCreating {len(samples_data)}x6 grid visualization...")
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    title = f"Validation Set - {step_name}"
    create_10x6_grid(samples_data, str(output_path), title)

    # Print summary
    avg_d1 = np.mean([s['d1'] for s in samples_data])
    avg_rmse = np.mean([s['rmse'] for s in samples_data])
    avg_abs_rel = np.mean([s['abs_rel'] for s in samples_data])

    print(f"\n{'='*60}")
    print(f"Validation Results Summary ({len(samples_data)} samples)")
    print(f"{'='*60}")
    print(f"  Avg d1:      {avg_d1:.4f}")
    print(f"  Avg RMSE:    {avg_rmse:.3f} μm")
    print(f"  Avg abs_rel: {avg_abs_rel:.4f}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
