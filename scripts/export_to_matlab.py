"""
MoGe-2 Export to MATLAB
GT와 Predicted Height Map을 .mat 파일로 저장
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import cv2
from scipy.io import savemat


def load_depth_vis_to_height(vis_path, invert=True):
    """Load colorized depth visualization and convert to height values"""
    img = cv2.imread(str(vis_path))
    if img is None:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if invert:
        gray = 255.0 - gray
    return gray


def export_sample_to_mat(sample_idx, gt_dir, pred_dir, output_dir, step_name):
    """Export GT and Predicted height maps to MATLAB .mat file"""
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

    # Calculate error
    abs_error = np.abs(gt_height - pred_height)

    # Create meshgrid
    h, w = gt_height.shape
    x = np.arange(w)
    y = np.arange(h)
    X, Y = np.meshgrid(x, y)

    # Save to .mat file
    mat_data = {
        'input_image': input_img,
        'gt_height': gt_height,
        'pred_height': pred_height,
        'abs_error': abs_error,
        'X': X,
        'Y': Y,
        'sample_name': sample_name,
        'step_name': step_name,
        'height': h,
        'width': w
    }

    output_path = Path(output_dir) / f'{step_name}_sample_{sample_name}.mat'
    savemat(str(output_path), mat_data)
    print(f"  Saved: {output_path}")

    return True


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--vis-dir', type=str, default='workspace/microscopy_v2/vis')
    parser.add_argument('--step', type=str, default='latest')
    parser.add_argument('--output-dir', type=str, default='workspace/microscopy_v2/matlab')
    parser.add_argument('--num-samples', type=int, default=5)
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

    print(f"Exporting {len(samples)} samples to MATLAB format...")

    for idx in samples:
        export_sample_to_mat(idx, gt_dir, pred_dir, output_dir, step_name)

    # Create MATLAB script for visualization
    matlab_script = '''%% MoGe-2 Height Map Visualization
% Load and visualize GT vs Predicted height maps

clear; clc; close all;

% Load data
data = load('step_00025000_sample_0000.mat');

%% 3D Surface Plot - Red/Blue colormap
figure('Position', [100, 100, 1400, 600]);

% GT Height Map
subplot(1, 2, 1);
surf(data.X, data.Y, data.gt_height, 'EdgeColor', 'none');
colormap(jet);  % or use 'coolwarm' if available
colorbar;
title('GT Height Map', 'FontSize', 14);
xlabel('X'); ylabel('Y'); zlabel('Height');
view(45, 45);
axis tight;

% Predicted Height Map
subplot(1, 2, 2);
surf(data.X, data.Y, data.pred_height, 'EdgeColor', 'none');
colormap(jet);
colorbar;
title('Predicted Height Map', 'FontSize', 14);
xlabel('X'); ylabel('Y'); zlabel('Height');
view(45, 45);
axis tight;

sgtitle(['MoGe-2 ' data.step_name ' - Sample ' data.sample_name], 'FontSize', 16);

%% 2D Height Map Comparison
figure('Position', [100, 100, 1200, 500]);

subplot(1, 3, 1);
imagesc(data.gt_height);
colormap(jet);
colorbar;
title('GT Height Map', 'FontSize', 12);
axis image;

subplot(1, 3, 2);
imagesc(data.pred_height);
colormap(jet);
colorbar;
title('Predicted Height Map', 'FontSize', 12);
axis image;

subplot(1, 3, 3);
imagesc(data.abs_error);
colormap(hot);
colorbar;
title('Absolute Error', 'FontSize', 12);
axis image;

%% Error Statistics
fprintf('\\n=== Error Statistics ===\\n');
fprintf('Mean Absolute Error: %.4f\\n', mean(data.abs_error(:)));
fprintf('Max Absolute Error: %.4f\\n', max(data.abs_error(:)));
fprintf('RMSE: %.4f\\n', sqrt(mean(data.abs_error(:).^2)));
'''

    script_path = output_dir / 'visualize_heightmap.m'
    with open(script_path, 'w') as f:
        f.write(matlab_script)
    print(f"\nMATLAB script saved: {script_path}")

    print(f"\nDone! Files saved to {output_dir}")
    print("\nIn MATLAB, run:")
    print(f"  cd('{output_dir}')")
    print("  visualize_heightmap")


if __name__ == '__main__':
    main()
