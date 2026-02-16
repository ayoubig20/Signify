# Signify - Mobile Sign Language Recognition System

A vision-based sign language recognition system optimized for real-time deployment on mobile devices. Implements a hybrid CNN-GRU architecture that processes Chinese Sign Language (CSL) videos with mobile-optimized performance.

## Architecture

**Seven-Stage Pipeline:**

1. **Data Preprocessing** - Frame normalization (224×224), temporal normalization (T=16), MediaPipe hand detection with Kalman filter smoothing
2. **Data Augmentation** - Spatial (flip, rotate, color jitter, blur) and temporal (cropping, speed variation) augmentations
3. **Feature Extraction** - MobileNetV2 backbone (ImageNet pretrained) producing 1280-dim feature vectors per frame
4. **Temporal Modeling** - 2-layer Bidirectional GRU (512 hidden units/direction) for gesture dynamics
5. **Classification** - Dual pathway: isolated (500-class softmax) and continuous (CTC decoding)
6. **Model Optimization** - Quantization (PTQ/QAT), structured pruning (10-40%), knowledge distillation
7. **Mobile Deployment** - TFLite conversion with NNAPI acceleration for Android

## Project Structure

```
sign_language_recognition/
├── src/
│   ├── models/           # CNN-GRU architecture
│   ├── data/             # Preprocessing, augmentation, dataset loading
│   ├── optimization/     # Quantization, pruning, distillation
│   ├── training/         # Training loop, validation, config
│   ├── evaluation/       # Metrics, robustness testing, statistics
│   └── deployment/       # TFLite conversion, Android integration
├── android_app/          # Android application with CameraX
├── notebooks/            # Jupyter notebooks for experimentation
├── requirements.txt
└── setup.py
```

## Quick Start

### Installation

```bash
pip install -r requirements.txt
```

### Training

```python
from src.models.hybrid_architecture import HybridCNNGRU
from src.data.dataset_loader import create_data_loaders
from src.training.config import TrainingConfig
from src.training.trainer import Trainer

config = TrainingConfig(
    data_root='data/csl',
    num_classes=500,
    batch_size=16,
    learning_rate=0.001,
    num_epochs=100,
)

loaders = create_data_loaders(config.data_root, batch_size=config.batch_size)
trainer = Trainer(config=config)
history = trainer.train(loaders['train'], loaders['val'])
```

### Model Optimization

```python
from src.optimization.quantization import ModelQuantizer
from src.optimization.pruning import StructuredPruner
from src.optimization.knowledge_distillation import KnowledgeDistiller

# Quantization
quantizer = ModelQuantizer(model)
quantized = quantizer.post_training_quantize(calibration_loader)

# Pruning
pruner = StructuredPruner(model)
pruned = pruner.prune_and_finetune(train_loader, val_loader, sparsity=0.3)

# Knowledge Distillation
distiller = KnowledgeDistiller(teacher_model=model, temperature=3.0, alpha=0.5)
student = distiller.create_student('small')
distiller.distill(student, train_loader, val_loader)
```

### Mobile Deployment

```python
from src.deployment.model_converter import ModelConverter

converter = ModelConverter(model)
converter.convert_to_tflite('android_app/app/src/main/assets/sign_model.tflite')
```

## Dataset

**Chinese Sign Language (CSL):**
- 500 sign classes, 25,000 videos, 50 signers
- Signer-independent split: 70% train / 15% val / 15% test

## Performance Targets

| Metric | Target |
|--------|--------|
| Top-1 Accuracy | >90% |
| Inference Speed | <100ms/frame |
| Model Size | <50MB (TFLite) |
| Real-time FPS | >15 FPS |
| Energy | <500 mAh/hour |

## Training Configuration

- **Optimizer**: Adam (lr=0.001, β₁=0.9, β₂=0.999)
- **Regularization**: Weight decay λ=10⁻⁴, gradient clipping=5.0
- **Batch Size**: 16
- **Mixed Precision**: PyTorch AMP enabled
- **Seed**: 42 (reproducible)

## Evaluation

Comprehensive evaluation including:
- Top-1/Top-5 accuracy, per-class F1 scores
- McNemar's test and bootstrap confidence intervals (1000 iterations)
- Robustness testing: lighting (20-10,000 lux), noise, spatial transforms
- Mobile performance profiling: latency, throughput, memory, energy

## License

This project is for research and educational purposes.
