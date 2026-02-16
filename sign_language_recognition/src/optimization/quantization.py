"""Model quantization for mobile deployment.

Implements Post-Training Quantization (PTQ) and Quantization-Aware Training (QAT)
for converting FP32 models to INT8 with minimal accuracy loss. Uses PyTorch's
quantization framework with calibration dataset support.
"""

import copy
import logging
import torch
import torch.nn as nn
import torch.quantization as quant
from typing import Optional

logger = logging.getLogger(__name__)


class ModelQuantizer:
    """Quantization pipeline for model compression.

    Supports both Post-Training Quantization (PTQ) for quick compression
    and Quantization-Aware Training (QAT) for higher accuracy retention.

    Args:
        model: The model to quantize.
        device: Device for computation.
    """

    def __init__(self, model: nn.Module, device: str = "cpu"):
        self.original_model = model
        self.device = device

    def post_training_quantize(
        self,
        calibration_loader,
        num_calibration_batches: int = 100,
        backend: str = "fbgemm",
    ) -> nn.Module:
        """Apply Post-Training Quantization (PTQ).

        Calibrates quantization parameters using representative data,
        then converts FP32 weights and activations to INT8.

        Args:
            calibration_loader: DataLoader with representative calibration data.
            num_calibration_batches: Number of batches for calibration.
            backend: Quantization backend ('fbgemm' for x86, 'qnnpack' for ARM).

        Returns:
            Quantized model.
        """
        torch.backends.quantized.engine = backend

        # Prepare model for static quantization
        model = copy.deepcopy(self.original_model).to("cpu")
        model.eval()

        # Fuse modules (Conv+BN+ReLU)
        model = self._fuse_modules(model)

        # Attach quantization stubs
        model.qconfig = quant.get_default_qconfig(backend)
        quant.prepare(model, inplace=True)

        # Calibration pass
        logger.info(f"Calibrating with {num_calibration_batches} batches...")
        with torch.no_grad():
            for i, batch in enumerate(calibration_loader):
                if i >= num_calibration_batches:
                    break
                frames = batch["frames"].to("cpu")
                model(frames)

        # Convert to quantized model
        quantized_model = quant.convert(model, inplace=False)

        # Compute compression stats
        original_size = self._get_model_size(self.original_model)
        quantized_size = self._get_model_size(quantized_model)
        logger.info(
            f"PTQ: {original_size:.2f}MB -> {quantized_size:.2f}MB "
            f"({original_size / quantized_size:.1f}x compression)"
        )

        return quantized_model

    def quantization_aware_training(
        self,
        train_loader,
        val_loader,
        num_epochs: int = 10,
        learning_rate: float = 1e-4,
        backend: str = "fbgemm",
    ) -> nn.Module:
        """Apply Quantization-Aware Training (QAT).

        Fine-tunes the model with fake quantization operators to simulate
        INT8 inference during training, yielding better accuracy than PTQ.

        Args:
            train_loader: Training DataLoader.
            val_loader: Validation DataLoader.
            num_epochs: Number of QAT fine-tuning epochs.
            learning_rate: Learning rate for QAT fine-tuning.
            backend: Quantization backend.

        Returns:
            Quantized model after QAT.
        """
        torch.backends.quantized.engine = backend

        model = copy.deepcopy(self.original_model).to("cpu")
        model.train()

        # Fuse modules
        model = self._fuse_modules(model)

        # QAT config
        model.qconfig = quant.get_default_qat_qconfig(backend)
        quant.prepare_qat(model, inplace=True)

        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        criterion = nn.CrossEntropyLoss()

        logger.info(f"Starting QAT for {num_epochs} epochs...")
        for epoch in range(num_epochs):
            model.train()
            total_loss = 0.0

            for batch in train_loader:
                frames = batch["frames"].to("cpu")
                labels = batch["labels"].to("cpu")

                optimizer.zero_grad()
                outputs = model(frames)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            avg_loss = total_loss / max(len(train_loader), 1)

            # Validation
            model.eval()
            correct = 0
            total = 0
            with torch.no_grad():
                for batch in val_loader:
                    frames = batch["frames"].to("cpu")
                    labels = batch["labels"].to("cpu")
                    outputs = model(frames)
                    _, predicted = outputs.max(1)
                    correct += predicted.eq(labels).sum().item()
                    total += labels.size(0)

            val_acc = 100.0 * correct / max(total, 1)
            logger.info(
                f"QAT Epoch {epoch + 1}/{num_epochs} - "
                f"Loss: {avg_loss:.4f}, Val Acc: {val_acc:.2f}%"
            )

        # Convert to fully quantized model
        model.eval()
        quantized_model = quant.convert(model, inplace=False)

        return quantized_model

    def _fuse_modules(self, model: nn.Module) -> nn.Module:
        """Fuse Conv-BN-ReLU sequences for quantization efficiency.

        Args:
            model: Model with unfused modules.

        Returns:
            Model with fused modules.
        """
        # Fuse backbone convolution blocks where possible
        for name, module in model.named_modules():
            if hasattr(module, "features"):
                for idx, block in enumerate(module.features):
                    if hasattr(block, "conv"):
                        # InvertedResidual blocks in MobileNetV2
                        layers_to_fuse = []
                        for sub_idx, sub_module in enumerate(block.conv):
                            if isinstance(sub_module, nn.Conv2d):
                                # Check if next is BatchNorm
                                next_idx = sub_idx + 1
                                if next_idx < len(block.conv) and isinstance(
                                    block.conv[next_idx], nn.BatchNorm2d
                                ):
                                    layers_to_fuse.append(
                                        [str(sub_idx), str(next_idx)]
                                    )
                        if layers_to_fuse:
                            try:
                                torch.quantization.fuse_modules(
                                    block.conv, layers_to_fuse, inplace=True
                                )
                            except Exception:
                                pass  # Skip unfusable patterns

        return model

    @staticmethod
    def _get_model_size(model: nn.Module) -> float:
        """Calculate model size in MB.

        Args:
            model: PyTorch model.

        Returns:
            Model size in megabytes.
        """
        import tempfile
        import os

        with tempfile.NamedTemporaryFile(delete=False) as f:
            torch.save(model.state_dict(), f.name)
            size_mb = os.path.getsize(f.name) / (1024 * 1024)
            os.unlink(f.name)
        return size_mb

    def compare_accuracy(
        self,
        original_model: nn.Module,
        quantized_model: nn.Module,
        test_loader,
    ) -> dict:
        """Compare accuracy between original and quantized models.

        Args:
            original_model: FP32 model.
            quantized_model: INT8 quantized model.
            test_loader: Test DataLoader.

        Returns:
            Dictionary with accuracy comparison results.
        """
        results = {}
        for name, model in [
            ("original", original_model),
            ("quantized", quantized_model),
        ]:
            model.eval()
            correct = 0
            total = 0
            with torch.no_grad():
                for batch in test_loader:
                    frames = batch["frames"].to("cpu")
                    labels = batch["labels"].to("cpu")
                    outputs = model(frames)
                    _, predicted = outputs.max(1)
                    correct += predicted.eq(labels).sum().item()
                    total += labels.size(0)

            results[name] = {
                "accuracy": 100.0 * correct / max(total, 1),
                "size_mb": self._get_model_size(model),
            }

        results["accuracy_drop"] = (
            results["original"]["accuracy"] - results["quantized"]["accuracy"]
        )
        results["compression_ratio"] = (
            results["original"]["size_mb"] / max(results["quantized"]["size_mb"], 0.01)
        )

        return results
