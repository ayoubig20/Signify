"""Performance profiling for sign language recognition model.

Measures inference latency, throughput, model size, memory consumption,
and estimates energy characteristics for mobile deployment assessment.
"""

import os
import time
import logging
import torch
import torch.nn as nn
import numpy as np
from typing import Optional

logger = logging.getLogger(__name__)


class PerformanceProfiler:
    """Comprehensive performance profiling for mobile deployment.

    Measures inference speed, memory footprint, and provides estimates
    for mobile-specific metrics like energy consumption.

    Args:
        model: The model to profile.
        device: Profiling device.
        input_shape: Model input shape (B, T, C, H, W).
    """

    def __init__(
        self,
        model: nn.Module,
        device: str = "cuda",
        input_shape: tuple = (1, 16, 3, 224, 224),
    ):
        self.model = model.to(device)
        self.model.eval()
        self.device = device
        self.input_shape = input_shape

    def measure_latency(
        self,
        num_warmup: int = 10,
        num_iterations: int = 100,
    ) -> dict:
        """Measure inference latency statistics.

        Runs warmup iterations followed by timed iterations to measure
        per-frame and per-sequence inference latency.

        Args:
            num_warmup: Number of warmup iterations.
            num_iterations: Number of timed iterations.

        Returns:
            Dictionary with latency statistics (ms).
        """
        dummy_input = torch.randn(*self.input_shape).to(self.device)
        num_frames = self.input_shape[1]

        # Warmup
        with torch.no_grad():
            for _ in range(num_warmup):
                self.model(dummy_input)

        if self.device == "cuda":
            torch.cuda.synchronize()

        # Timed iterations
        latencies = []
        with torch.no_grad():
            for _ in range(num_iterations):
                if self.device == "cuda":
                    torch.cuda.synchronize()
                start = time.perf_counter()

                self.model(dummy_input)

                if self.device == "cuda":
                    torch.cuda.synchronize()
                end = time.perf_counter()

                latencies.append((end - start) * 1000)  # Convert to ms

        latencies = np.array(latencies)
        per_frame_latency = latencies / num_frames

        results = {
            "sequence_latency_ms": {
                "mean": float(np.mean(latencies)),
                "std": float(np.std(latencies)),
                "min": float(np.min(latencies)),
                "max": float(np.max(latencies)),
                "median": float(np.median(latencies)),
                "p95": float(np.percentile(latencies, 95)),
                "p99": float(np.percentile(latencies, 99)),
            },
            "per_frame_latency_ms": {
                "mean": float(np.mean(per_frame_latency)),
                "std": float(np.std(per_frame_latency)),
                "median": float(np.median(per_frame_latency)),
            },
            "throughput_fps": float(num_frames * 1000 / np.mean(latencies)),
            "num_frames": num_frames,
            "num_iterations": num_iterations,
        }

        logger.info(
            f"Latency: {results['sequence_latency_ms']['mean']:.2f} ± "
            f"{results['sequence_latency_ms']['std']:.2f} ms/sequence, "
            f"{results['per_frame_latency_ms']['mean']:.2f} ms/frame, "
            f"{results['throughput_fps']:.1f} FPS"
        )

        return results

    def measure_model_size(self) -> dict:
        """Measure model size in terms of parameters and storage.

        Returns:
            Dictionary with parameter counts and size estimates.
        """
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(
            p.numel() for p in self.model.parameters() if p.requires_grad
        )

        # Estimate storage sizes
        fp32_size = total_params * 4 / (1024 * 1024)
        fp16_size = total_params * 2 / (1024 * 1024)
        int8_size = total_params * 1 / (1024 * 1024)

        # Actual serialized size
        import tempfile

        with tempfile.NamedTemporaryFile(delete=False, suffix=".pth") as f:
            torch.save(self.model.state_dict(), f.name)
            actual_size = os.path.getsize(f.name) / (1024 * 1024)
            os.unlink(f.name)

        results = {
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "fp32_size_mb": fp32_size,
            "fp16_size_mb": fp16_size,
            "int8_size_mb": int8_size,
            "serialized_size_mb": actual_size,
        }

        logger.info(
            f"Model size: {total_params:,} params, "
            f"FP32: {fp32_size:.2f} MB, INT8: {int8_size:.2f} MB"
        )

        return results

    def measure_memory(self) -> dict:
        """Measure GPU/CPU memory consumption during inference.

        Returns:
            Dictionary with memory usage statistics.
        """
        if self.device == "cuda" and torch.cuda.is_available():
            return self._measure_cuda_memory()
        else:
            return self._measure_cpu_memory()

    def _measure_cuda_memory(self) -> dict:
        """Measure CUDA GPU memory usage."""
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()

        # Baseline memory
        baseline = torch.cuda.memory_allocated() / (1024 * 1024)

        dummy_input = torch.randn(*self.input_shape).to(self.device)
        with torch.no_grad():
            self.model(dummy_input)

        peak = torch.cuda.max_memory_allocated() / (1024 * 1024)
        current = torch.cuda.memory_allocated() / (1024 * 1024)

        results = {
            "baseline_mb": baseline,
            "peak_mb": peak,
            "current_mb": current,
            "inference_overhead_mb": peak - baseline,
            "device": "cuda",
        }

        logger.info(
            f"GPU Memory: baseline={baseline:.1f} MB, "
            f"peak={peak:.1f} MB, overhead={peak - baseline:.1f} MB"
        )

        return results

    def _measure_cpu_memory(self) -> dict:
        """Measure CPU memory usage using process info."""
        try:
            import psutil

            process = psutil.Process(os.getpid())
            baseline = process.memory_info().rss / (1024 * 1024)

            dummy_input = torch.randn(*self.input_shape)
            with torch.no_grad():
                self.model(dummy_input)

            peak = process.memory_info().rss / (1024 * 1024)

            return {
                "baseline_mb": baseline,
                "peak_mb": peak,
                "inference_overhead_mb": peak - baseline,
                "device": "cpu",
            }
        except ImportError:
            return {
                "status": "psutil not available",
                "device": "cpu",
            }

    def estimate_energy(
        self,
        latency_ms: float,
        target_fps: int = 15,
    ) -> dict:
        """Estimate energy consumption for mobile deployment.

        Provides rough estimates based on typical mobile SoC power characteristics.

        Args:
            latency_ms: Measured inference latency per sequence.
            target_fps: Target frames per second for real-time operation.

        Returns:
            Dictionary with energy estimates.
        """
        # Typical mobile GPU/NPU power consumption estimates
        gpu_power_w = 1.5  # Watts during active inference
        idle_power_w = 0.3  # Watts during idle

        # Compute duty cycle
        inference_time_per_second = (target_fps / self.input_shape[1]) * latency_ms / 1000
        duty_cycle = min(inference_time_per_second, 1.0)

        # Average power
        avg_power = duty_cycle * gpu_power_w + (1 - duty_cycle) * idle_power_w

        # Energy per hour
        energy_wh = avg_power  # Watts * 1 hour
        energy_mah = energy_wh / 3.7 * 1000  # Convert to mAh at 3.7V nominal

        results = {
            "duty_cycle": duty_cycle,
            "avg_power_watts": avg_power,
            "energy_per_hour_wh": energy_wh,
            "energy_per_hour_mah": energy_mah,
            "meets_target": energy_mah < 500,  # <500 mAh/hour target
            "target_fps": target_fps,
        }

        logger.info(
            f"Energy estimate: {energy_mah:.0f} mAh/hour "
            f"(duty cycle: {duty_cycle:.2%})"
        )

        return results

    def run_full_profile(self) -> dict:
        """Run complete performance profiling suite.

        Returns:
            Comprehensive profiling results.
        """
        logger.info("=== Starting full performance profile ===")

        results = {
            "latency": self.measure_latency(),
            "model_size": self.measure_model_size(),
            "memory": self.measure_memory(),
        }

        # Energy estimate based on measured latency
        mean_latency = results["latency"]["sequence_latency_ms"]["mean"]
        results["energy"] = self.estimate_energy(mean_latency)

        # Mobile deployment readiness assessment
        results["deployment_assessment"] = {
            "latency_target_100ms": mean_latency < 100,
            "size_target_50mb": results["model_size"]["fp32_size_mb"] < 50,
            "fps_target_15": results["latency"]["throughput_fps"] > 15,
            "energy_target_500mah": results["energy"]["meets_target"],
        }

        logger.info("=== Performance profile complete ===")
        return results
