#!/usr/bin/env python3
"""
Main evaluation script for tornado detection model.

Usage:
    # JSON mode - output probability statistics
    python main.py --file <radar_file> --mode json

    # Attention map mode - output raster heatmap
    python main.py --file <radar_file> --mode attention
    python main.py --file <radar_file> --mode attention --output <output.png>
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

from tornado_detection.pipeline.standard_loader import load_and_analyze
from tornado_detection.pipeline.raster_converter import PolarToRasterConverter
from tornado_detection.models.cnn import TornadoCNN
from tornado_detection.pipeline.attention import compute_gradcam


def load_model(model_path: str, input_channels: int = 3) -> TornadoCNN:
    """Load trained model from checkpoint."""
    checkpoint = torch.load(model_path, map_location='cpu')
    model_state = checkpoint.get('model_state_dict', checkpoint)
    
    # Get input channels from checkpoint or use default
    input_channels = checkpoint.get('input_channels', input_channels)
    
    model = TornadoCNN(num_classes=2, input_channels=input_channels)
    model.load_state_dict(model_state)
    model.eval()
    
    return model


def evaluate_radar_file(
    radar_file: str,
    model: TornadoCNN,
    mode: str = 'json',
    output_path: str = None
):
    """
    Evaluate a single radar file and output results.
    
    Args:
        radar_file: Path to NEXRAD radar file
        model: Trained TornadoCNN model
        mode: 'json' for probability stats, 'attention' for heatmap
        output_path: Output path for attention map (if mode='attention')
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
    
    # Prepare tensor - feature_stack shape is (channels, 256, 256)
    tensor = torch.from_numpy(feature_stack).float()  # Shape: (3, 256, 256)
    tensor = torch.nan_to_num(tensor, nan=0.0, posinf=100.0, neginf=-100.0)
    tensor = tensor.unsqueeze(0)  # Add batch dimension: (1, 3, 256, 256)
    
    # Step 3: Get prediction
    print("Running inference...")
    with torch.no_grad():
        output = model(tensor)
        logits = output['logits'] if isinstance(output, dict) else output
        prob = torch.softmax(logits, dim=1)
        prediction = torch.argmax(logits, dim=1).item()
        confidence = prob[0, prediction].item()
        
        # Get probabilities for both classes
        prob_tornado = prob[0, 1].item()  # Probability of tornado
        prob_no_tornado = prob[0, 0].item()  # Probability of no tornado
    
    # Step 4: Output based on mode
    if mode == 'json':
        # Output JSON statistics
        couplet_data = result.get('couplet_analysis', {})
        # Convert numpy types to Python types for JSON serialization
        couplet_json = {}
        for k, v in couplet_data.items():
            if hasattr(v, 'item'):  # numpy type
                couplet_json[k] = v.item()
            else:
                couplet_json[k] = v
        
        output_data = {
            'file': radar_file,
            'prediction': 'tornado' if prediction == 1 else 'no_tornado',
            'confidence': round(float(confidence) * 100, 2),
            'probabilities': {
                'tornado': round(float(prob_tornado) * 100, 2),
                'no_tornado': round(float(prob_no_tornado) * 100, 2)
            },
            'couplet_analysis': couplet_json
        }
        print(json.dumps(output_data, indent=2))
    
    elif mode == 'attention':
        # Generate attention map
        print("Generating attention map...")
        
        # Compute Grad-CAM attention map
        attention_map = compute_gradcam(model, tensor, class_idx=prediction)
        
        # Get velocity channel from feature stack (channel 1)
        velocity_channel = feature_stack  # feature_stack is already (3, 256, 256)
        velocity_channel = velocity_channel[1]  # Extract velocity channel (256, 256)
        
        # Create visualization
        from matplotlib.colors import LinearSegmentedColormap
        
        # Create custom colormap for attention (red-yellow for high attention)
        colors = [(1, 1, 1, 0), (1, 1, 0, 0.6), (1, 0, 0, 0.6)]
        cmap = LinearSegmentedColormap.from_list('attention', colors, N=256)
        
        # Create visualization
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        # Panel 1: Original radar (velocity)
        axes[0].imshow(velocity_channel, cmap='RdBu_r', vmin=-50, vmax=50)
        axes[0].set_title('Original Velocity Field', fontsize=12)
        axes[0].set_xlabel('Range (km)')
        axes[0].set_ylabel('Azimuth (degrees)')
        plt.colorbar(axes[0].images[0], ax=axes[0], label='Velocity (m/s)')
        
        # Panel 2: Attention heatmap
        attention_np = attention_map.squeeze().detach().numpy()
        im = axes[1].imshow(attention_np, cmap='hot', vmin=0, vmax=1)
        axes[1].set_title('Model Attention (Grad-CAM)', fontsize=12)
        axes[1].set_xlabel('Pixel')
        axes[1].set_ylabel('Pixel')
        plt.colorbar(im, ax=axes[1], label='Attention Weight')
        
        # Panel 3: Overlay
        axes[2].imshow(velocity_channel, cmap='RdBu_r', vmin=-50, vmax=50)
        axes[2].imshow(attention_np, cmap='hot', alpha=0.5, vmin=0, vmax=1)
        axes[2].set_title(f'Overlay (Prediction: {"Tornado" if prediction == 1 else "No Tornado"} - {confidence*100:.1f}%)', fontsize=12)
        axes[2].set_xlabel('Range (km)')
        axes[2].set_ylabel('Azimuth (degrees)')
        
        plt.tight_layout()
        
        # Save or show
        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            print(f"Attention map saved to: {output_path}")
        else:
            plt.show()
        
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='Evaluate tornado detection model on single radar scan')
    parser.add_argument('--file', type=str, required=True, help='Path to NEXRAD radar file')
    parser.add_argument('--mode', type=str, choices=['json', 'attention'], default='json',
                        help='Output mode: json for probability stats, attention for heatmap')
    parser.add_argument('--output', type=str, default=None,
                        help='Output path for attention map (only used in attention mode)')
    parser.add_argument('--model', type=str, default='experiments/training_output/best_model.pth',
                        help='Path to trained model checkpoint')
    
    args = parser.parse_args()
    
    # Check file exists
    if not Path(args.file).exists():
        print(f"Error: Radar file not found: {args.file}", file=sys.stderr)
        sys.exit(1)
    
    # Load model
    print(f"Loading model from: {args.model}")
    model = load_model(args.model)
    
    # Evaluate
    evaluate_radar_file(
        radar_file=args.file,
        model=model,
        mode=args.mode,
        output_path=args.output
    )


if __name__ == '__main__':
    main()
