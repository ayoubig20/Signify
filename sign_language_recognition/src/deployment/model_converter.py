"""Model conversion pipeline from PyTorch to TensorFlow Lite.

Handles conversion of trained PyTorch models to TFLite format via ONNX
intermediate representation, with support for quantization and
optimization during conversion.
"""

import os
import logging
import tempfile
import numpy as np
import torch
import torch.nn as nn
from typing import Optional

logger = logging.getLogger(__name__)


class ModelConverter:
    """Converts PyTorch sign language models to TFLite for mobile deployment.

    Pipeline: PyTorch -> ONNX -> TensorFlow SavedModel -> TFLite

    Args:
        model: Trained PyTorch model.
        input_shape: Expected input tensor shape (B, T, C, H, W).
        num_frames: Number of frames per input sequence.
    """

    def __init__(
        self,
        model: nn.Module,
        input_shape: tuple = (1, 16, 3, 224, 224),
        num_frames: int = 16,
    ):
        self.model = model
        self.input_shape = input_shape
        self.num_frames = num_frames

    def export_to_onnx(
        self,
        output_path: str,
        opset_version: int = 12,
        dynamic_axes: Optional[dict] = None,
    ) -> str:
        """Export PyTorch model to ONNX format.

        Args:
            output_path: Path for the ONNX output file.
            opset_version: ONNX opset version (default 12).
            dynamic_axes: Optional dynamic axes specification.

        Returns:
            Path to the exported ONNX model.
        """
        self.model.eval()
        dummy_input = torch.randn(*self.input_shape)

        if dynamic_axes is None:
            dynamic_axes = {
                "input": {0: "batch_size"},
                "output": {0: "batch_size"},
            }

        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

        torch.onnx.export(
            self.model,
            dummy_input,
            output_path,
            export_params=True,
            opset_version=opset_version,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes=dynamic_axes,
        )

        file_size = os.path.getsize(output_path) / (1024 * 1024)
        logger.info(f"Exported ONNX model to {output_path} ({file_size:.2f} MB)")
        return output_path

    def convert_to_tflite(
        self,
        output_path: str,
        quantize: bool = True,
        calibration_data: Optional[np.ndarray] = None,
    ) -> str:
        """Convert PyTorch model to TFLite via ONNX intermediate.

        Args:
            output_path: Path for the TFLite output file.
            quantize: Whether to apply INT8 quantization.
            calibration_data: Representative data for quantization calibration.

        Returns:
            Path to the converted TFLite model.
        """
        try:
            import tensorflow as tf
            import onnx
            from onnx_tf.backend import prepare
        except ImportError:
            logger.error(
                "TFLite conversion requires: tensorflow, onnx, onnx-tf. "
                "Install with: pip install tensorflow onnx onnx-tf"
            )
            return self._convert_via_trace(output_path, quantize, calibration_data)

        # Step 1: Export to ONNX
        with tempfile.TemporaryDirectory() as tmpdir:
            onnx_path = os.path.join(tmpdir, "model.onnx")
            self.export_to_onnx(onnx_path)

            # Step 2: Convert ONNX to TF SavedModel
            onnx_model = onnx.load(onnx_path)
            tf_rep = prepare(onnx_model)
            saved_model_path = os.path.join(tmpdir, "saved_model")
            tf_rep.export_graph(saved_model_path)

            # Step 3: Convert SavedModel to TFLite
            converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_path)

            if quantize:
                converter.optimizations = [tf.lite.Optimize.DEFAULT]
                if calibration_data is not None:
                    def representative_dataset():
                        for i in range(min(100, len(calibration_data))):
                            yield [calibration_data[i : i + 1].astype(np.float32)]
                    converter.representative_dataset = representative_dataset
                    converter.target_spec.supported_ops = [
                        tf.lite.OpsSet.TFLITE_BUILTINS_INT8
                    ]
                    converter.inference_input_type = tf.uint8
                    converter.inference_output_type = tf.uint8

            tflite_model = converter.convert()

            os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
            with open(output_path, "wb") as f:
                f.write(tflite_model)

        file_size = os.path.getsize(output_path) / (1024 * 1024)
        logger.info(f"Converted TFLite model to {output_path} ({file_size:.2f} MB)")
        return output_path

    def _convert_via_trace(
        self,
        output_path: str,
        quantize: bool = True,
        calibration_data: Optional[np.ndarray] = None,
    ) -> str:
        """Fallback conversion using PyTorch tracing and direct TFLite write.

        Used when onnx-tf is not available. Exports a traced TorchScript model
        and provides instructions for manual TFLite conversion.

        Args:
            output_path: Target output path.
            quantize: Whether to quantize.
            calibration_data: Calibration data.

        Returns:
            Path to the TorchScript model (as .pt).
        """
        self.model.eval()
        dummy_input = torch.randn(*self.input_shape)

        traced = torch.jit.trace(self.model, dummy_input)

        pt_path = output_path.replace(".tflite", ".pt")
        traced.save(pt_path)

        file_size = os.path.getsize(pt_path) / (1024 * 1024)
        logger.info(
            f"Saved TorchScript model to {pt_path} ({file_size:.2f} MB). "
            f"For TFLite conversion, install onnx-tf and re-run."
        )
        return pt_path

    def validate_tflite_model(
        self,
        tflite_path: str,
        test_input: Optional[np.ndarray] = None,
    ) -> dict:
        """Validate TFLite model by comparing outputs with PyTorch model.

        Args:
            tflite_path: Path to TFLite model file.
            test_input: Optional test input array.

        Returns:
            Validation results with output comparison.
        """
        try:
            import tensorflow as tf
        except ImportError:
            logger.warning("TensorFlow not available for TFLite validation")
            return {"status": "skipped", "reason": "tensorflow not installed"}

        if test_input is None:
            test_input = np.random.randn(*self.input_shape).astype(np.float32)

        # PyTorch inference
        self.model.eval()
        with torch.no_grad():
            pt_input = torch.from_numpy(test_input)
            pt_output = self.model(pt_input).numpy()

        # TFLite inference
        interpreter = tf.lite.Interpreter(model_path=tflite_path)
        interpreter.allocate_tensors()

        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()

        interpreter.set_tensor(input_details[0]["index"], test_input)
        interpreter.invoke()
        tflite_output = interpreter.get_tensor(output_details[0]["index"])

        # Compare outputs
        max_diff = np.max(np.abs(pt_output - tflite_output))
        mean_diff = np.mean(np.abs(pt_output - tflite_output))

        results = {
            "status": "success",
            "max_difference": float(max_diff),
            "mean_difference": float(mean_diff),
            "pytorch_output_shape": list(pt_output.shape),
            "tflite_output_shape": list(tflite_output.shape),
            "model_size_mb": os.path.getsize(tflite_path) / (1024 * 1024),
        }

        logger.info(
            f"TFLite validation: max_diff={max_diff:.6f}, "
            f"mean_diff={mean_diff:.6f}"
        )

        return results

    def get_model_info(self) -> dict:
        """Get information about the PyTorch model for conversion planning.

        Returns:
            Dictionary with model statistics.
        """
        total_params = sum(p.numel() for p in self.model.parameters())
        fp32_size = total_params * 4 / (1024 * 1024)
        int8_size = total_params * 1 / (1024 * 1024)

        return {
            "total_parameters": total_params,
            "fp32_size_mb": fp32_size,
            "estimated_int8_size_mb": int8_size,
            "input_shape": list(self.input_shape),
            "num_frames": self.num_frames,
        }
