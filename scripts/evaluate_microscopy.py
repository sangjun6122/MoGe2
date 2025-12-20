"""
MoGe-2 Microscopy Evaluation Script
RMSE, d1, abs_rel 등 메트릭 계산
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import numpy as np
from tqdm import tqdm
from PIL import Image
import cv2

from moge.model import MoGeModel


def load_depth(path, max_depth=100.0):
    """Load depth map from PNG (16-bit)"""
    depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if depth is None:
        return None
    depth = depth.astype(np.float32) / 65535.0 * max_depth
    return depth


def eval_depth(pred, target):
    """Calculate depth metrics"""
    # Ensure same shape
    if pred.shape != target.shape:
        pred = cv2.resize(pred, (target.shape[1], target.shape[0]), interpolation=cv2.INTER_LINEAR)

    # Valid mask
    valid = (target > 0.1) & (target < 100.0)
    if valid.sum() < 10:
        return None

    pred_valid = pred[valid]
    target_valid = target[valid]

    # Scale alignment (least squares)
    scale = np.median(target_valid) / np.median(pred_valid)
    pred_valid = pred_valid * scale

    # Metrics
    thresh = np.maximum(pred_valid / target_valid, target_valid / pred_valid)
    d1 = (thresh < 1.25).mean()
    d2 = (thresh < 1.25 ** 2).mean()
    d3 = (thresh < 1.25 ** 3).mean()

    rmse = np.sqrt(((pred_valid - target_valid) ** 2).mean())
    abs_rel = (np.abs(pred_valid - target_valid) / target_valid).mean()
    sq_rel = (((pred_valid - target_valid) ** 2) / target_valid).mean()

    return {
        'd1': d1, 'd2': d2, 'd3': d3,
        'rmse': rmse, 'abs_rel': abs_rel, 'sq_rel': sq_rel,
        'scale': scale
    }


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--data-dir', type=str, default='data/microscopy')
    parser.add_argument('--index', type=str, default='.val.txt')
    parser.add_argument('--max-samples', type=int, default=100)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load model
    print(f"Loading model from {args.checkpoint}")
    model = MoGeModel.from_pretrained(args.checkpoint)
    model.to(device)
    model.eval()

    # Load data list
    data_dir = Path(args.data_dir)
    index_file = data_dir / args.index

    if index_file.exists():
        with open(index_file, 'r') as f:
            samples = [line.strip() for line in f if line.strip()]
    else:
        # Find all samples
        samples = sorted([d.name for d in data_dir.iterdir() if d.is_dir() and (d / 'image.png').exists()])

    samples = samples[:args.max_samples]
    print(f"Evaluating {len(samples)} samples")

    # Evaluate
    results = {
        'd1': [], 'd2': [], 'd3': [],
        'rmse': [], 'abs_rel': [], 'sq_rel': []
    }

    for sample_name in tqdm(samples, desc='Evaluating'):
        sample_dir = data_dir / sample_name

        # Load image
        img_path = sample_dir / 'image.png'
        if not img_path.exists():
            img_path = sample_dir / 'image.jpg'
        if not img_path.exists():
            continue

        image = Image.open(img_path).convert('RGB')

        # Load GT depth
        depth_path = sample_dir / 'depth.png'
        if not depth_path.exists():
            continue
        gt_depth = load_depth(depth_path)
        if gt_depth is None:
            continue

        # Inference
        with torch.no_grad():
            output = model.infer(image)
            pred_depth = output['depth'].cpu().numpy()

        # Evaluate
        metrics = eval_depth(pred_depth, gt_depth)
        if metrics is None:
            continue

        for k in results.keys():
            results[k].append(metrics[k])

    # Print results
    print("\n" + "="*60)
    print(f"MoGe-2 Evaluation Results ({len(results['rmse'])} samples)")
    print("="*60)
    print(f"  d1:      {np.mean(results['d1']):.4f}")
    print(f"  d2:      {np.mean(results['d2']):.4f}")
    print(f"  d3:      {np.mean(results['d3']):.4f}")
    print(f"  RMSE:    {np.mean(results['rmse']):.4f} μm")
    print(f"  abs_rel: {np.mean(results['abs_rel']):.4f}")
    print(f"  sq_rel:  {np.mean(results['sq_rel']):.4f}")
    print("="*60)


if __name__ == '__main__':
    main()
