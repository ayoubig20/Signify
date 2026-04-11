#!/usr/bin/env python3
"""
Convert trained PyTorch sign language model to TFLite for Android deployment.

Usage:
    python convert_model.py --checkpoint path/to/best_model.pth --output sign_model.tflite
    python convert_model.py --checkpoint path/to/best_model.pth --output sign_model.tflite --quantize
    python convert_model.py --checkpoint path/to/best_model.pth --output sign_model.tflite --format onnx

This script loads your trained HybridCNNGRU checkpoint and converts it to
TFLite format ready for the Android app. Place the output .tflite file in:
    android_app/app/src/main/assets/sign_model.tflite
"""

import argparse
import os
import sys
import tempfile
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from models.hybrid_architecture import HybridCNNGRU


def load_model(checkpoint_path: str, num_classes: int, device: str) -> HybridCNNGRU:
    """Load trained model from checkpoint."""
    model = HybridCNNGRU(
        num_classes=num_classes,
        feature_dim=1280,
        gru_hidden=512,
        gru_layers=2,
        pretrained_backbone=False,
        mode="isolated",
    )

    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Handle both raw state_dict and full checkpoint formats
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"Loaded checkpoint (epoch {checkpoint.get('epoch', '?')}, "
              f"val_acc={checkpoint.get('best_val_acc', '?')})")
    else:
        model.load_state_dict(checkpoint)
        print("Loaded raw state_dict")

    model.eval()
    return model


def export_onnx(model: HybridCNNGRU, output_path: str, num_frames: int):
    """Export model to ONNX format."""
    dummy = torch.randn(1, num_frames, 3, 224, 224)

    torch.onnx.export(
        model,
        dummy,
        output_path,
        export_params=True,
        opset_version=12,
        do_constant_folding=True,
        input_names=["video_input"],
        output_names=["class_logits"],
        dynamic_axes={
            "video_input": {0: "batch_size"},
            "class_logits": {0: "batch_size"},
        },
    )
    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"ONNX model saved: {output_path} ({size_mb:.2f} MB)")


def export_torchscript(model: HybridCNNGRU, output_path: str, num_frames: int):
    """Export model to TorchScript format."""
    dummy = torch.randn(1, num_frames, 3, 224, 224)
    traced = torch.jit.trace(model, dummy)
    traced.save(output_path)
    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"TorchScript model saved: {output_path} ({size_mb:.2f} MB)")


def convert_to_tflite(
    model: HybridCNNGRU,
    output_path: str,
    num_frames: int,
    quantize: bool = False,
):
    """Convert PyTorch model to TFLite via ONNX."""
    try:
        import tensorflow as tf
        import onnx
        from onnx_tf.backend import prepare
    except ImportError:
        print("\nERROR: TFLite conversion requires additional packages.")
        print("Install them with:")
        print("  pip install tensorflow onnx onnx-tf")
        print("\nAlternative: Export to ONNX first, then convert manually:")
        print(f"  python convert_model.py --checkpoint <path> --output model.onnx --format onnx")
        sys.exit(1)

    with tempfile.TemporaryDirectory() as tmpdir:
        # Step 1: PyTorch -> ONNX
        onnx_path = os.path.join(tmpdir, "model.onnx")
        print("[1/3] Exporting to ONNX...")
        export_onnx(model, onnx_path, num_frames)

        # Step 2: ONNX -> TF SavedModel
        print("[2/3] Converting ONNX to TensorFlow...")
        onnx_model = onnx.load(onnx_path)
        tf_rep = prepare(onnx_model)
        saved_model_path = os.path.join(tmpdir, "saved_model")
        tf_rep.export_graph(saved_model_path)

        # Step 3: TF SavedModel -> TFLite
        print("[3/3] Converting to TFLite...")
        converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_path)

        if quantize:
            print("  Applying INT8 quantization...")
            converter.optimizations = [tf.lite.Optimize.DEFAULT]

            # Generate representative dataset for calibration
            def representative_dataset():
                for _ in range(100):
                    data = np.random.randn(1, num_frames, 3, 224, 224).astype(np.float32)
                    yield [data]

            converter.representative_dataset = representative_dataset
            converter.target_spec.supported_ops = [
                tf.lite.OpsSet.TFLITE_BUILTINS_INT8
            ]
            converter.inference_input_type = tf.float32
            converter.inference_output_type = tf.float32

        tflite_model = converter.convert()

    # Save TFLite model
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(tflite_model)

    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"\nTFLite model saved: {output_path} ({size_mb:.2f} MB)")

    if quantize:
        print("  (INT8 quantized)")

    return output_path


def generate_labels(output_path: str, num_classes: int):
    """Generate default labels file."""
    with open(output_path, "w") as f:
        for i in range(num_classes):
            f.write(f"sign_{i:03d}\n")
    print(f"Labels file saved: {output_path} ({num_classes} classes)")


def main():
    parser = argparse.ArgumentParser(
        description="Convert trained sign language model for Android deployment"
    )
    parser.add_argument(
        "--checkpoint", required=True,
        help="Path to trained model checkpoint (.pth file)"
    )
    parser.add_argument(
        "--output", default="sign_model.tflite",
        help="Output model path (default: sign_model.tflite)"
    )
    parser.add_argument(
        "--format", choices=["tflite", "onnx", "torchscript"], default="tflite",
        help="Output format (default: tflite)"
    )
    parser.add_argument(
        "--num-classes", type=int, default=500,
        help="Number of sign classes (default: 500)"
    )
    parser.add_argument(
        "--num-frames", type=int, default=16,
        help="Number of input frames (default: 16)"
    )
    parser.add_argument(
        "--quantize", action="store_true",
        help="Apply INT8 quantization for smaller model size"
    )
    parser.add_argument(
        "--labels", default=None,
        help="Path to custom labels file. If not provided, generates default labels."
    )
    parser.add_argument(
        "--copy-to-app", action="store_true",
        help="Copy output model and labels to android_app/app/src/main/assets/"
    )

    args = parser.parse_args()

    if not os.path.exists(args.checkpoint):
        print(f"ERROR: Checkpoint not found: {args.checkpoint}")
        sys.exit(1)

    device = "cpu"  # Conversion runs on CPU
    print(f"Loading model from: {args.checkpoint}")
    model = load_model(args.checkpoint, args.num_classes, device)

    # Model info
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")
    print(f"Model size (FP32): {total_params * 4 / (1024*1024):.2f} MB")
    print(f"Input shape: (1, {args.num_frames}, 3, 224, 224)")
    print(f"Output classes: {args.num_classes}")
    print()

    # Convert
    if args.format == "tflite":
        convert_to_tflite(model, args.output, args.num_frames, args.quantize)
    elif args.format == "onnx":
        export_onnx(model, args.output, args.num_frames)
    elif args.format == "torchscript":
        export_torchscript(model, args.output, args.num_frames)

    # Copy to Android assets if requested
    if args.copy_to_app:
        assets_dir = os.path.join(
            os.path.dirname(__file__),
            "android_app", "app", "src", "main", "assets"
        )
        os.makedirs(assets_dir, exist_ok=True)

        import shutil
        dest = os.path.join(assets_dir, "sign_model.tflite")
        shutil.copy2(args.output, dest)
        print(f"Copied model to: {dest}")

        labels_dest = os.path.join(assets_dir, "labels.txt")
        if args.labels and os.path.exists(args.labels):
            shutil.copy2(args.labels, labels_dest)
        else:
            generate_labels(labels_dest, args.num_classes)
        print(f"Labels saved to: {labels_dest}")

    print("\nDone! Next steps:")
    print(f"  1. Place '{os.path.basename(args.output)}' in android_app/app/src/main/assets/")
    print("  2. Place your 'labels.txt' in the same assets/ folder")
    print("  3. Build and run the Android app")


if __name__ == "__main__":
    main()
