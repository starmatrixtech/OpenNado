#!/usr/bin/env python3
"""
Main evaluation script for tornado detection model.

Usage:
    # JSON mode - output probability statistics
    python main.py --file <radar_file> --mode json

    # Attention map mode - output raster heatmap
    python main.py --file <radar_file> --mode attention
    python main.py --file <radar_file> --mode attention --output <output.png>

    # Segmentation mode - output U-Net rotation mask
    python main.py --file <radar_file> --mode segmentation
    python main.py --file <radar_file> --mode segmentation --output <output.png>

    # Combined mode - classification + segmentation + attention
    python main.py --file <radar_file> --mode full
    python main.py --file <radar_file> --mode full --output <output.png>
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from tornado_detection.pipeline.standard_loader import load_and_analyze
from tornado_detection.pipeline.raster_converter import PolarToRasterConverter
from tornado_detection.models.cnn import TornadoCNN
from tornado_detection.pipeline.attention import compute_gradcam
from tornado_detection.segmentation.unet_model import UNet


# Default model paths
DEFAULT_CNN_MODEL = 'experiments/training_output/best_model.pth'
DEFAULT_UNET_MODEL = 'experiments/physics_segmentation_training/best_model.pth'


def load_cnn_model(model_path: str, input_channels: int = 3) -> TornadoCNN:
    """Load trained CNN classifier from checkpoint."""
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
    model_state = checkpoint.get('model_state_dict', checkpoint)
    
    # Get input channels from checkpoint or use default
    input_channels = checkpoint.get('input_channels', input_channels)
    
    model = TornadoCNN(num_classes=2, input_channels=input_channels)
    model.load_state_dict(model_state)
    model.eval()
    
    return model


def load_unet_model(model_path: str, in_channels: int = 3, out_channels: int = 1) -> UNet:
    """Load trained U-Net segmentation model from checkpoint."""
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
    model_state = checkpoint.get('model_state_dict', checkpoint)
    
    model = UNet(in_channels=in_channels, out_channels=out_channels)
    model.load_state_dict(model_state)
    model.eval()
    
    return model


def prepare_tensor(feature_stack: np.ndarray) -> torch.Tensor:
    """
    Convert feature stack to normalized tensor.
    
    Args:
        feature_stack: numpy array of shape (channels, 256, 256)
        
    Returns:
        Tensor of shape (1, channels, 256, 256) with NaN replaced
    """
    tensor = torch.from_numpy(feature_stack).float()
    tensor = torch.nan_to_num(tensor, nan=0.0, posinf=100.0, neginf=-100.0)
    tensor = tensor.unsqueeze(0)  # Add batch dimension
    return tensor


def run_classification(model: TornadoCNN, tensor: torch.Tensor) -> dict:
    """
    Run CNN classification inference.
    
    Returns:
        Dict with prediction, confidence, probabilities
    """
    with torch.no_grad():
        output = model(tensor)
        logits = output['logits'] if isinstance(output, dict) else output
        prob = torch.softmax(logits, dim=1)
        prediction = torch.argmax(logits, dim=1).item()
        confidence = prob[0, prediction].item()
        prob_tornado = prob[0, 1].item()
        prob_no_tornado = prob[0, 0].item()
    
    return {
        'prediction': 'tornado' if prediction == 1 else 'no_tornado',
        'confidence': round(float(confidence) * 100, 2),
        'probabilities': {
            'tornado': round(float(prob_tornado) * 100, 2),
            'no_tornado': round(float(prob_no_tornado) * 100, 2)
        }
    }


def run_segmentation(model: UNet, tensor: torch.Tensor, threshold: float = 0.05) -> dict:
    """
    Run U-Net segmentation inference.
    
    Args:
        model: Trained U-Net model
        tensor: Input tensor (1, C, H, W)
        threshold: Probability threshold for binary mask
        
    Returns:
        Dict with segmentation mask, statistics
    """
    with torch.no_grad():
        output = model(tensor)
        prob = torch.sigmoid(output).squeeze().cpu().numpy()
    
    # Binary mask
    binary_mask = (prob > threshold).astype(float)
    
    # Statistics
    pred_max = float(prob.max())
    pred_mean = float(prob.mean())
    pred_pixels = int(binary_mask.sum())
    total_pixels = binary_mask.size
    
    return {
        'mask': prob,
        'binary_mask': binary_mask,
        'pred_max': round(pred_max, 4),
        'pred_mean': round(pred_mean, 4),
        'pred_pixels': pred_pixels,
        'total_pixels': total_pixels,
        'coverage_pct': round(pred_pixels / total_pixels * 100, 4)
    }


def evaluate_radar_file(
    radar_file: str,
    mode: str = 'json',
    output_path: str = None,
    cnn_model_path: str = DEFAULT_CNN_MODEL,
    unet_model_path: str = DEFAULT_UNET_MODEL,
    seg_threshold: float = 0.05
):
    """
    Evaluate a single radar file and output results.
    
    Args:
        radar_file: Path to NEXRAD radar file
        mode: 'json', 'attention', 'segmentation', or 'full'
        output_path: Output path for visualization (if applicable)
        cnn_model_path: Path to CNN classifier checkpoint
        unet_model_path: Path to U-Net segmentation checkpoint
        seg_threshold: Threshold for U-Net binary mask
    """
    # Step 1: Load radar data using standardized loader
    print(f"Loading radar file: {radar_file}")
    result = load_and_analyze(radar_file)
    
    # Step 2: Convert to raster
    print("Converting to raster...")
    converter = PolarToRasterConverter(grid_size=256)
    feature_stack = converter.create_feature_stack(
        loader_result=result,
        features=['reflectivity', 'velocity', 'velocity_abs']
    )
    
    # Prepare tensor
    tensor = prepare_tensor(feature_stack)
    
    # Load models as needed
    cnn_model = None
    unet_model = None
    
    if mode in ('json', 'attention', 'full'):
        if Path(cnn_model_path).exists():
            print(f"Loading CNN classifier from: {cnn_model_path}")
            cnn_model = load_cnn_model(cnn_model_path)
        else:
            print(f"Warning: CNN model not found at {cnn_model_path}, skipping classification")
    
    if mode in ('segmentation', 'full'):
        if Path(unet_model_path).exists():
            print(f"Loading U-Net segmentation from: {unet_model_path}")
            unet_model = load_unet_model(unet_model_path)
        else:
            print(f"Warning: U-Net model not found at {unet_model_path}, skipping segmentation")
    
    # Run inferences
    classification = None
    segmentation = None
    attention_map = None
    
    if cnn_model:
        print("Running CNN classification...")
        classification = run_classification(cnn_model, tensor)
    
    if unet_model:
        print("Running U-Net segmentation...")
        segmentation = run_segmentation(unet_model, tensor, seg_threshold)
    
    if mode == 'attention' and cnn_model:
        print("Generating Grad-CAM attention map...")
        attention_map = compute_gradcam(cnn_model, tensor, 
                                        class_idx=1 if classification['prediction'] == 'tornado' else 0)
    
    # Step 3: Output based on mode
    if mode == 'json':
        # Output JSON statistics
        couplet_data = result.get('couplet_analysis', {})
        couplet_json = {}
        for k, v in couplet_data.items():
            if hasattr(v, 'item'):
                couplet_json[k] = v.item()
            else:
                couplet_json[k] = v
        
        output_data = {
            'file': radar_file,
            'prediction': classification['prediction'],
            'confidence': classification['confidence'],
            'probabilities': classification['probabilities'],
            'couplet_analysis': couplet_json
        }
        print(json.dumps(output_data, indent=2))
    
    elif mode == 'segmentation':
        # Output segmentation results
        output_data = {
            'file': radar_file,
            'segmentation': {
                'pred_max': segmentation['pred_max'],
                'pred_mean': segmentation['pred_mean'],
                'pred_pixels': segmentation['pred_pixels'],
                'total_pixels': segmentation['total_pixels'],
                'coverage_pct': segmentation['coverage_pct']
            }
        }
        if classification:
            output_data['classification'] = {
                'prediction': classification['prediction'],
                'confidence': classification['confidence'],
                'probabilities': classification['probabilities']
            }
        
        print(json.dumps(output_data, indent=2))
        
        # Save visualization if output path provided
        if output_path:
            save_segmentation_viz(feature_stack, segmentation, classification, output_path)
    
    elif mode == 'attention':
        # Generate attention map visualization
        velocity_channel = feature_stack[1]  # Velocity channel
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        axes[0].imshow(velocity_channel, cmap='RdBu_r', vmin=-50, vmax=50)
        axes[0].set_title('Original Velocity Field', fontsize=12)
        axes[0].set_xlabel('Range (km)')
        axes[0].set_ylabel('Azimuth (degrees)')
        plt.colorbar(axes[0].images[0], ax=axes[0], label='Velocity (m/s)')
        
        attention_np = attention_map.squeeze().detach().numpy()
        im = axes[1].imshow(attention_np, cmap='hot', vmin=0, vmax=1)
        axes[1].set_title('Model Attention (Grad-CAM)', fontsize=12)
        axes[1].set_xlabel('Pixel')
        axes[1].set_ylabel('Pixel')
        plt.colorbar(im, ax=axes[1], label='Attention Weight')
        
        axes[2].imshow(velocity_channel, cmap='RdBu_r', vmin=-50, vmax=50)
        axes[2].imshow(attention_np, cmap='hot', alpha=0.5, vmin=0, vmax=1)
        axes[2].set_title(f'Overlay ({classification["prediction"]} - {classification["confidence"]:.1f}%)', fontsize=12)
        axes[2].set_xlabel('Range (km)')
        axes[2].set_ylabel('Azimuth (degrees)')
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            print(f"Attention map saved to: {output_path}")
        else:
            plt.show()
        
        plt.close(fig)
    
    elif mode == 'full':
        # Combined output: classification + segmentation + visualization
        print("\n" + "=" * 60)
        print("FULL EVALUATION RESULTS")
        print("=" * 60)
        
        if classification:
            print(f"\nClassification: {classification['prediction'].upper()}")
            print(f"  Confidence: {classification['confidence']:.1f}%")
            print(f"  Tornado prob: {classification['probabilities']['tornado']:.1f}%")
        
        if segmentation:
            print(f"\nSegmentation:")
            print(f"  Pred max: {segmentation['pred_max']:.4f}")
            print(f"  Pred pixels: {segmentation['pred_pixels']}")
            print(f"  Coverage: {segmentation['coverage_pct']:.2f}%")
        
        couplet_data = result.get('couplet_analysis', {})
        if couplet_data:
            print(f"\nCouplet Analysis:")
            for k, v in couplet_data.items():
                if hasattr(v, 'item'):
                    print(f"  {k}: {v.item()}")
                else:
                    print(f"  {k}: {v}")
        
        # Save combined visualization
        if output_path:
            save_full_viz(feature_stack, segmentation, classification, output_path)
        else:
            # Default output path
            stem = Path(radar_file).stem
            output_path = f'output_{stem}_full.png'
            save_full_viz(feature_stack, segmentation, classification, output_path)
            print(f"\nFull visualization saved to: {output_path}")


def save_segmentation_viz(feature_stack: np.ndarray, segmentation: dict,
                          classification: dict = None, output_path: str = None):
    """Save segmentation visualization."""
    if output_path is None:
        return
    
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    
    # Reflectivity
    axes[0].imshow(feature_stack[0], cmap='inferno', vmin=0, vmax=1)
    axes[0].set_title('Reflectivity', fontsize=12)
    axes[0].axis('off')
    
    # Velocity
    axes[1].imshow(feature_stack[1], cmap='RdBu_r', vmin=-50, vmax=50)
    axes[1].set_title('Velocity', fontsize=12)
    axes[1].axis('off')
    
    # Segmentation mask
    axes[2].imshow(segmentation['mask'], cmap='viridis', vmin=0, vmax=1)
    axes[2].set_title(f'Segmentation Mask\nMax: {segmentation["pred_max"]:.3f}', fontsize=12)
    axes[2].axis('off')
    
    # Binary overlay
    overlay = np.zeros((256, 256, 3), dtype=float)
    overlay[:, :, :] = np.abs(feature_stack[1])[:, :, np.newaxis] / max(np.abs(feature_stack[1]).max(), 1e-8)
    overlay[segmentation['binary_mask'] > 0, 0] = 1  # Red for rotation zone
    overlay[segmentation['binary_mask'] > 0, 1] = 0.5  # Orange tint
    axes[3].imshow(np.clip(overlay, 0, 1))
    axes[3].set_title(f'Rotation Zone Overlay\nPixels: {segmentation["pred_pixels"]}', fontsize=12)
    axes[3].axis('off')
    
    title = f'Segmentation'
    if classification:
        title += f' | {classification["prediction"]} ({classification["confidence"]:.1f}%)'
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Segmentation visualization saved to: {output_path}")


def save_full_viz(feature_stack: np.ndarray, segmentation: dict,
                  classification: dict = None, output_path: str = None):
    """Save combined classification + segmentation visualization."""
    if output_path is None:
        return
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # Row 1: Input channels
    axes[0, 0].imshow(feature_stack[0], cmap='inferno', vmin=0, vmax=1)
    axes[0, 0].set_title('Reflectivity', fontsize=12)
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(feature_stack[1], cmap='RdBu_r', vmin=-50, vmax=50)
    axes[0, 1].set_title('Velocity', fontsize=12)
    axes[0, 1].axis('off')
    
    axes[0, 2].imshow(feature_stack[2], cmap='viridis', vmin=0, vmax=1)
    axes[0, 2].set_title('Velocity Abs', fontsize=12)
    axes[0, 2].axis('off')
    
    # Row 2: Segmentation
    axes[1, 0].imshow(segmentation['mask'], cmap='viridis', vmin=0, vmax=1)
    axes[1, 0].set_title(f'U-Net Mask\nMax: {segmentation["pred_max"]:.3f}', fontsize=12)
    axes[1, 0].axis('off')
    
    # Binary mask
    axes[1, 1].imshow(segmentation['binary_mask'], cmap='viridis', vmin=0, vmax=1)
    axes[1, 1].set_title(f'Binary Mask\nPixels: {segmentation["pred_pixels"]}', fontsize=12)
    axes[1, 1].axis('off')
    
    # Overlay
    overlay = np.zeros((256, 256, 3), dtype=float)
    overlay[:, :, :] = np.abs(feature_stack[1])[:, :, np.newaxis] / max(np.abs(feature_stack[1]).max(), 1e-8)
    overlay[segmentation['binary_mask'] > 0, 0] = 1
    overlay[segmentation['binary_mask'] > 0, 1] = 0.5
    axes[1, 2].imshow(np.clip(overlay, 0, 1))
    axes[1, 2].set_title(f'Rotation Zone Overlay\nCoverage: {segmentation["coverage_pct"]:.2f}%', fontsize=12)
    axes[1, 2].axis('off')
    
    title = 'Full Evaluation'
    if classification:
        title += f' | {classification["prediction"]} ({classification["confidence"]:.1f}%)'
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description='Evaluate tornado detection model on single radar scan',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Modes:
  json          CNN classification only (JSON output)
  attention     CNN Grad-CAM attention map
  segmentation  U-Net rotation zone segmentation
  full          Combined classification + segmentation + visualization

Examples:
  python main.py --file data/nexrad/events/KTLX_20130520/KTLX20130520_195527_V06 --mode json
  python main.py --file data/nexrad/events/KTLX_20130520/KTLX20130520_195527_V06 --mode segmentation
  python main.py --file data/nexrad/events/KTLX_20130520/KTLX20130520_195527_V06 --mode full --output result.png
        """
    )
    parser.add_argument('--file', type=str, required=False,
                        help='Path to NEXRAD radar file (required for json/segmentation/attention/full modes)')
    parser.add_argument('--mode', type=str, choices=['json', 'attention', 'segmentation', 'full', 'batch'],
                        default='json', help='Evaluation mode. Use "batch" to process a directory of .V06 files.')
    parser.add_argument('--output', type=str, default=None,
                        help='Output path for visualization (segmentation/full mode)')
    parser.add_argument('--cnn-model', type=str, default=DEFAULT_CNN_MODEL,
                        help='Path to CNN classifier checkpoint')
    parser.add_argument('--unet-model', type=str, default=DEFAULT_UNET_MODEL,
                        help='Path to U-Net segmentation checkpoint')
    parser.add_argument('--seg-threshold', type=float, default=0.05,
                        help='Threshold for U-Net binary mask (default: 0.05)')
    
    args = parser.parse_args()

    # Batch mode: delegate to batch_segmentation runner
    if args.mode == 'batch':
        if not args.file:
            print("Error: --file is required for batch mode (use a directory path)", file=sys.stderr)
            sys.exit(1)

        # Import batch runner from sibling experiments module
        import sys as _sys
        from pathlib import Path as _Path
        _batch_dir = (_Path(__file__).resolve().parent / 'experiments')
        if str(_batch_dir) not in _sys.path:
            _sys.path.insert(0, str(_batch_dir))

        from batch_segmentation import run_batch, collect_files

        file_paths = collect_files(args.file)
        output_path = args.output or 'experiments/batch_results.json'

        tracker_params = {}

        batch = run_batch(
            file_paths=file_paths,
            unet_model_path=args.unet_model,
            output_path=output_path,
            vis=False,
            threshold=args.seg_threshold,
            grid_size=256,
            tracker_params=tracker_params,
        )

        # Print summary
        summary = batch.summary
        print("\n" + "=" * 60)
        print("BATCH SEGMENTATION SUMMARY")
        print("=" * 60)
        print(f"  Total scans:          {summary['total_scans']}")
        print(f"  Scans with objects:   {summary['scans_with_objects']}")
        print(f"  Object ratio:         {summary['object_ratio']:.1%}")
        print(f"  Total tracks:         {summary['total_tracks']}")
        print(f"  Persistent (3+):      {summary['persistent_tracks']}")
        print(f"  Transient:            {summary['transient_tracks']}")
        print(f"  Mean pred_max:        {summary['scan_stats']['mean_pred_max']:.4f}")
        print(f"  Max pred_max:         {summary['scan_stats']['max_pred_max']:.4f}")
        print(f"  Mean coverage:        {summary['scan_stats']['mean_coverage_pct']:.4f}%")
        print("=" * 60)
        print(f"\nResults: {output_path}")
        return

    # Single-file modes
    if not args.file or not Path(args.file).exists():
        print(f"Error: Radar file not found: {args.file}", file=sys.stderr)
        sys.exit(1)

    # Evaluate
    evaluate_radar_file(
        radar_file=args.file,
        mode=args.mode,
        output_path=args.output,
        cnn_model_path=args.cnn_model,
        unet_model_path=args.unet_model,
        seg_threshold=args.seg_threshold
    )


if __name__ == '__main__':
    main()
