#!/usr/bin/env python3
"""
Attention Map Visualization for Tornado Detection Model

This script extracts and visualizes the attention weights from the trained CNN model
to show which regions of the radar data contribute most to tornado detection.
"""

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import glob
import os

from tornado_detection.pipeline.standard_loader import load_and_analyze
from tornado_detection.pipeline.raster_converter import PolarToRasterConverter
from tornado_detection.models.cnn import TornadoCNN


def extract_attention_map(model, tensor, layer_name='attention'):
    """
    Extract attention weights from the model.
    
    Args:
        model: Trained TornadoCNN model
        tensor: Input tensor (batch_size, channels, height, width)
        layer_name: Name of the attention layer to extract
        
    Returns:
        attention_map: Attention weights for visualization
    """
    model.eval()
    
    # We'll use a hook to capture attention weights during forward pass
    attention_weights = None
    
    def attention_hook(module, input, output):
        nonlocal attention_weights
        # Capture the attention weights if they exist
        if isinstance(output, dict) and 'attention' in output:
            attention_weights = output['attention']
        elif hasattr(module, 'attention_weights'):
            attention_weights = module.attention_weights
    
    # Register hook on the attention layer
    # Assuming attention is in the last layer before classification
    hook = model.layer4[-1].register_forward_hook(attention_hook)
    
    # Forward pass
    with torch.no_grad():
        output = model(tensor)
    
    # Remove hook
    hook.remove()
    
    # If we didn't get attention from hook, try to compute it
    if attention_weights is None:
        # Use Grad-CAM as fallback
        attention_weights = compute_gradcam(model, tensor)
    
    return attention_weights


def compute_gradcam(model, tensor, class_idx=1):
    """
    Compute Grad-CAM heatmap showing important regions.
    
    Args:
        model: Trained CNN model
        tensor: Input tensor
        class_idx: Class index for tornado (default 1)
        
    Returns:
        gradcam_map: Grad-CAM heatmap
    """
    model.eval()
    
    # Storage for activations and gradients
    activations = None
    gradients = None
    
    def activation_hook(module, input, output):
        nonlocal activations
        activations = output[0] if isinstance(output, tuple) else output
    
    def gradient_hook(module, grad_input, grad_output):
        nonlocal gradients
        gradients = grad_output[0]
    
    # Register hooks on the last convolutional block (conv_block4)
    hook1 = model.conv_block4.register_forward_hook(activation_hook)
    hook2 = model.conv_block4.register_full_backward_hook(gradient_hook)
    
    # Forward pass
    with torch.set_grad_enabled(True):
        output = model(tensor)
        if isinstance(output, dict):
            logits = output['logits']
        else:
            logits = output
        
        # Get probability for tornado class
        prob = torch.softmax(logits, dim=1)[0, class_idx]
    
    # Backward pass
    model.zero_grad()
    prob.backward()
    
    # Compute Grad-CAM
    if gradients is not None and activations is not None:
        # Global average pooling over spatial dimensions
        weights = torch.mean(gradients, dim=(2, 3), keepdim=True)
        
        # Weighted combination of activations
        gradcam = torch.sum(weights * activations, dim=1, keepdim=True)
        
        # ReLU to focus on positive contributions
        gradcam = F.relu(gradcam)
        
        # Upsample to input size
        gradcam = F.interpolate(
            gradcam, 
            size=tensor.shape[2:], 
            mode='bilinear', 
            align_corners=False
        )
        
        # Normalize to [0, 1]
        gradcam = (gradcam - gradcam.min()) / (gradcam.max() - gradcam.min() + 1e-8)
    else:
        # Fallback: uniform attention
        gradcam = torch.ones(1, 1, *tensor.shape[2:])
    
    # Remove hooks
    hook1.remove()
    hook2.remove()
    
    return gradcam[0].cpu()


def create_attention_overlay(radar_image, attention_map, alpha=0.6):
    """
    Create an overlay of attention map on radar image.
    
    Args:
        radar_image: Original radar image (reflectivity or velocity)
        attention_map: Attention weights (256, 256)
        alpha: Transparency of overlay
        
    Returns:
        overlay: Combined image
    """
    # Create custom colormap for attention (red-yellow for high attention)
    colors = [(1, 1, 1, 0), (1, 1, 0, alpha), (1, 0, 0, alpha)]
    cmap = LinearSegmentedColormap.from_list('attention', colors, N=256)
    
    # Create overlay
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Original radar
    axes[0].imshow(radar_image, cmap='RdBu_r', vmin=-50, vmax=50)
    axes[0].set_title('Original Radar (Velocity)', fontsize=12)
    axes[0].set_xlabel('X (km)')
    axes[0].set_ylabel('Y (km)')
    axes[0].axis('off')
    
    # Attention heatmap
    im1 = axes[1].imshow(attention_map, cmap='hot', vmin=0, vmax=1)
    axes[1].set_title('Model Attention (Where it "sees" tornado)', fontsize=12)
    axes[1].set_xlabel('X (pixels)')
    axes[1].set_ylabel('Y (pixels)')
    plt.colorbar(im1, ax=axes[1], label='Attention Weight')
    
    # Overlay
    axes[2].imshow(radar_image, cmap='RdBu_r', vmin=-50, vmax=50)
    axes[2].imshow(attention_map, cmap='hot', alpha=0.5, vmin=0, vmax=1)
    axes[2].set_title('Attention Overlay on Radar', fontsize=12)
    axes[2].set_xlabel('X (km)')
    axes[2].set_ylabel('Y (km)')
    axes[2].axis('off')
    
    plt.tight_layout()
    return fig


def visualize_attention_for_event(event_path, model, converter, output_dir):
    """
    Generate attention visualizations for a single event.
    
    Args:
        event_path: Path to NEXRAD file
        model: Trained model
        converter: Raster converter
        output_dir: Directory to save outputs
    """
    print(f"\nProcessing: {os.path.basename(event_path)}")
    
    # Load radar data
    result = load_and_analyze(event_path)
    
    # Convert to raster using create_feature_stack
    feature_stack = converter.create_feature_stack(
        loader_result=result,
        features=['reflectivity', 'velocity', 'velocity_abs']
    )
    tensor = torch.from_numpy(feature_stack).unsqueeze(0)  # Add batch dimension
    tensor = torch.nan_to_num(tensor, nan=0.0, posinf=100.0, neginf=-100.0)  # Handle NaN/Inf
    
    # Get prediction
    with torch.no_grad():
        output = model(tensor)
        logits = output['logits'] if isinstance(output, dict) else output
        prob = torch.softmax(logits, dim=1)
        prediction = torch.argmax(logits, dim=1).item()
        confidence = float(prob[0, prediction].item())
        is_tornado = prediction == 1
        
        # Handle NaN confidence
        if confidence != confidence:  # NaN check
            confidence = 0.0
    
    # Extract attention map
    attention_map = compute_gradcam(model, tensor)
    
    # Get velocity channel from feature stack (channel 1)
    velocity_channel = feature_stack[1]  # Shape: (256, 256)
    
    # Create visualization
    fig = create_attention_overlay(
        velocity_channel,
        attention_map.squeeze().detach().numpy(),
        alpha=0.6
    )
    
    # Add prediction info
    plt.suptitle(
        f"Attention Map Visualization\n"
        f"Prediction: {'Tornado' if is_tornado else 'No Tornado'} "
        f"(Confidence: {confidence:.1%})",
        y=1.02,
        fontsize=14,
        fontweight='bold'
    )
    
    # Save
    event_name = os.path.basename(event_path).replace('.V06', '').replace('.v06', '')
    output_path = os.path.join(output_dir, f"attention_{event_name}.png")
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Saved: {output_path}")
    print(f"  Prediction: {'Tornado' if is_tornado else 'No Tornado'} ({confidence:.1%})")
    
    return is_tornado, confidence, attention_map


def main():
    """Main function to generate attention visualizations for all events."""
    
    # Configuration - handle files with or without extension
    event_files = (
        glob.glob("data/nexrad/events/*/*.V06") + 
        glob.glob("data/nexrad/events/*/*.v06") + 
        glob.glob("data/nexrad/events/*/[A-Z]*[0-9]")  # Files without extension
    )
    # Remove duplicates and sort
    event_files = sorted(set(event_files))
    model_path = "experiments/training_output/best_model.pth"
    output_dir = "experiments/attention_outputs"
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    print("=" * 60)
    print("ATTENTION MAP VISUALIZATION FOR NEXRAD EVENTS")
    print("=" * 60)
    print(f"Found {len(event_files)} events to process")
    
    # Load model
    print(f"\nLoading model from: {model_path}")
    checkpoint = torch.load(model_path, map_location='cpu')
    model_state = checkpoint.get('model_state_dict', checkpoint)
    input_channels = checkpoint.get('input_channels', 3)
    
    model = TornadoCNN(num_classes=2, input_channels=input_channels)
    model.load_state_dict(model_state)
    model.eval()
    
    # Initialize converter
    converter = PolarToRasterConverter(grid_size=256)
    
    # Process all events
    tornado_count = 0
    non_tornado_count = 0
    
    for event_path in sorted(event_files):
        is_tornado, confidence, _ = visualize_attention_for_event(
            event_path, model, converter, output_dir
        )
        
        if is_tornado:
            tornado_count += 1
        else:
            non_tornado_count += 1
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Total events processed: {len(event_files)}")
    print(f"Tornado events visualized: {tornado_count}")
    print(f"Non-tornado events visualized: {non_tornado_count}")
    print(f"\nOutputs saved to: {output_dir}/")
    print("Files created:")
    for f in sorted(os.listdir(output_dir)):
        if f.endswith('.png'):
            print(f"  - {f}")
    
    # Create summary report
    summary_path = os.path.join(output_dir, "attention_summary.txt")
    with open(summary_path, 'w') as f:
        f.write("ATTENTION MAP VISUALIZATION SUMMARY\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Total events: {len(event_files)}\n")
        f.write(f"Tornado events: {tornado_count}\n")
        f.write(f"Non-tornado events: {non_tornado_count}\n\n")
        f.write(f"Model: {model_path}\n")
        f.write(f"Output directory: {output_dir}/\n\n")
        f.write("Generated visualizations show:\n")
        f.write("1. Original radar velocity field\n")
        f.write("2. Model attention heatmap (where model 'sees' tornado)\n")
        f.write("3. Overlay of attention on radar\n\n")
        f.write("High attention regions (red/yellow) indicate\n")
        f.write("areas most important for tornado prediction.\n")
    
    print(f"\nSummary saved to: {summary_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
