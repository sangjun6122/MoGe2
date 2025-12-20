"""
Training progress visualization script
Shows depth prediction improvement across training steps
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


def create_comparison_grid(vis_dir: Path, sample_idx: int = 0, output_path: str = None):
    """Create comparison grid showing training progress"""

    # Key training steps to compare
    steps = [0, 10000, 20000, 30000]

    fig = plt.figure(figsize=(20, 12))
    fig.suptitle(f'MoGe Microscopy Training Progress - Sample {sample_idx:04d}', fontsize=16, fontweight='bold')

    # Create grid: GT row + prediction rows
    n_steps = len(steps)
    gs = gridspec.GridSpec(2, n_steps + 1, figure=fig, hspace=0.1, wspace=0.05)

    # Load GT
    gt_dir = vis_dir / 'gt' / f'{sample_idx:04d}'
    if gt_dir.exists():
        gt_image = Image.open(gt_dir / 'image.jpg')
        gt_depth = Image.open(gt_dir / 'depth_vis.png')
    else:
        print(f"GT not found for sample {sample_idx}")
        return

    # Row 1: Image and GT depth
    ax_img = fig.add_subplot(gs[0, 0])
    ax_img.imshow(gt_image)
    ax_img.set_title('Input Image', fontsize=10)
    ax_img.axis('off')

    ax_gt = fig.add_subplot(gs[1, 0])
    ax_gt.imshow(gt_depth)
    ax_gt.set_title('GT Depth', fontsize=10)
    ax_gt.axis('off')

    # Predictions at each step
    for i, step in enumerate(steps):
        step_dir = vis_dir / f'step_{step:08d}' / f'{sample_idx:04d}'

        ax_pred = fig.add_subplot(gs[0, i + 1])
        ax_depth = fig.add_subplot(gs[1, i + 1])

        if step_dir.exists():
            pred_depth = Image.open(step_dir / 'depth_vis.png')
            ax_pred.imshow(gt_image)
            ax_pred.set_title(f'Step {step:,}', fontsize=10)
            ax_depth.imshow(pred_depth)
            ax_depth.set_title(f'Predicted Depth', fontsize=9)
        else:
            ax_pred.text(0.5, 0.5, 'N/A', ha='center', va='center', fontsize=12)
            ax_depth.text(0.5, 0.5, 'N/A', ha='center', va='center', fontsize=12)
            ax_pred.set_title(f'Step {step:,}', fontsize=10)

        ax_pred.axis('off')
        ax_depth.axis('off')

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {output_path}")

    return fig


def create_multi_sample_comparison(vis_dir: Path, output_path: str = None):
    """Create comparison showing multiple samples at key steps"""

    steps = [0, 10000, 20000, 30000]
    samples = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18]  # 10 samples

    fig, axes = plt.subplots(len(samples), len(steps) + 2, figsize=(20, 22))
    fig.suptitle('MoGe Microscopy: Training Progress Comparison', fontsize=14, fontweight='bold')

    for row, sample_idx in enumerate(samples):
        # GT
        gt_dir = vis_dir / 'gt' / f'{sample_idx:04d}'
        if gt_dir.exists():
            gt_image = Image.open(gt_dir / 'image.jpg')
            gt_depth = Image.open(gt_dir / 'depth_vis.png')

            axes[row, 0].imshow(gt_image)
            axes[row, 1].imshow(gt_depth)

        if row == 0:
            axes[row, 0].set_title('Input', fontsize=10)
            axes[row, 1].set_title('GT Depth', fontsize=10)

        axes[row, 0].axis('off')
        axes[row, 1].axis('off')
        axes[row, 0].set_ylabel(f'Sample {sample_idx}', fontsize=9)

        # Predictions at each step
        for col, step in enumerate(steps):
            step_dir = vis_dir / f'step_{step:08d}' / f'{sample_idx:04d}'
            ax = axes[row, col + 2]

            if step_dir.exists():
                pred_depth = Image.open(step_dir / 'depth_vis.png')
                ax.imshow(pred_depth)
            else:
                ax.text(0.5, 0.5, 'N/A', ha='center', va='center')

            if row == 0:
                ax.set_title(f'Step {step:,}', fontsize=10)
            ax.axis('off')

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {output_path}")

    return fig


def create_10x6_grid(vis_dir: Path, output_path: str = None):
    """Create 10x6 grid: 10 samples x (Input, GT, Step 0, 10k, 20k, 30k)"""

    steps = [0, 10000, 20000, 30000]
    samples = list(range(10))  # 10 samples

    fig, axes = plt.subplots(10, 6, figsize=(18, 28))
    fig.suptitle('MoGe Microscopy Training Progress (10 samples x 6 columns)', fontsize=16, fontweight='bold', y=0.995)

    # Column titles
    col_titles = ['Input', 'GT Depth', 'Step 0', 'Step 10,000', 'Step 20,000', 'Step 30,000']

    for row, sample_idx in enumerate(samples):
        gt_dir = vis_dir / 'gt' / f'{sample_idx:04d}'

        # Column 0: Input image
        if gt_dir.exists() and (gt_dir / 'image.jpg').exists():
            img = Image.open(gt_dir / 'image.jpg')
            axes[row, 0].imshow(img)
        axes[row, 0].axis('off')
        if row == 0:
            axes[row, 0].set_title(col_titles[0], fontsize=11, fontweight='bold')

        # Column 1: GT Depth
        if gt_dir.exists() and (gt_dir / 'depth_vis.png').exists():
            gt_depth = Image.open(gt_dir / 'depth_vis.png')
            axes[row, 1].imshow(gt_depth)
        axes[row, 1].axis('off')
        if row == 0:
            axes[row, 1].set_title(col_titles[1], fontsize=11, fontweight='bold')

        # Columns 2-5: Predictions at each step
        for col, step in enumerate(steps):
            step_dir = vis_dir / f'step_{step:08d}' / f'{sample_idx:04d}'
            ax = axes[row, col + 2]

            if step_dir.exists() and (step_dir / 'depth_vis.png').exists():
                pred_depth = Image.open(step_dir / 'depth_vis.png')
                ax.imshow(pred_depth)
            else:
                ax.set_facecolor('black')

            ax.axis('off')
            if row == 0:
                ax.set_title(col_titles[col + 2], fontsize=11, fontweight='bold')

    plt.subplots_adjust(wspace=0.02, hspace=0.02, top=0.97, bottom=0.01, left=0.01, right=0.99)

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
        print(f"Saved: {output_path}")

    return fig


def main():
    vis_dir = Path('workspace/microscopy_v2/vis')
    output_dir = Path('workspace/microscopy_v2/training_progress')
    output_dir.mkdir(exist_ok=True)

    # Create single sample detailed comparison
    print("Creating single sample comparison...")
    create_comparison_grid(vis_dir, sample_idx=0,
                          output_path=str(output_dir / 'progress_sample_0.png'))

    # Create multi-sample overview
    print("Creating multi-sample comparison...")
    create_multi_sample_comparison(vis_dir,
                                   output_path=str(output_dir / 'progress_overview.png'))

    # Create 10x6 grid
    print("Creating 10x6 grid...")
    create_10x6_grid(vis_dir,
                     output_path=str(output_dir / 'progress_10x6_grid.png'))

    print(f"\nVisualization saved to: {output_dir}")


if __name__ == '__main__':
    main()
