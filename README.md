# Carcassonne Tile Classification

MobileNetV2-based deep learning model for classifying Carcassonne tile edges and features. Part of the Carcassonne AR pipeline for real-time tile recognition on iOS.

## Overview

This project trains a multi-output neural network to classify:
- **Edge types** (4 directions): Field, Road, City, River
- **Tile features**: Shield, Monastery, Separated Cities

The trained model is exported to CoreML for seamless integration with iOS applications.

**Training Environment:** Windows PC with RTX 3080, Python + CUDA, TensorFlow/Keras
**Target Platform:** iOS (CoreML)
**Dataset:** 749 photos covering 84 unique tile types (72 base + 12 river expansion)

## Workflow Pipeline

This project fits into the broader Carcassonne AR workflow:

```
AR Pipeline → Tile Detection → [Tile Classification] → Game Logic
```

1. **AR Pipeline**: Camera feed and world tracking
2. **Tile Detection**: Locates tiles in the scene
3. **Tile Classification** (this project): Identifies tile type and orientation
4. **Game Logic**: Validates placement and manages game state

## Setup

### Requirements

- Python 3.10+
- CUDA-compatible GPU (recommended for training)
- Labeled tile photos in `raw_photos/`

### Environment

```bash
# Create and activate a virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies (includes CUDA support for TensorFlow)
pip install -r requirements.txt

# Verify GPU is available
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

If the GPU check prints an empty list, verify your NVIDIA drivers and CUDA toolkit are installed.

## Training

### 1. Prepare Your Data

Place your tile photos in `raw_photos/`. Filename format:

```
{N}{E}{S}{W}[modifiers][_duplicateNum].ext
```

- **Positions 1-4**: Edge types (`c`=city, `r`=road, `w`=river, `g`=field)
- **Modifiers**: `s`=shield, `m`=monastery, `X`=separated cities
- **Duplicate counter**: `_1`, `_2`, etc. (optional)

Example: `wcwcXm_1.jpeg` = River-City-River-City with separated cities and monastery, duplicate #1

### 2. Parse Labels

```bash
python scripts/parse_labels.py
```

Extracts labels from filenames into `processed/labels.json` and displays edge/feature distribution.

### 3. Preprocess Images

```bash
python scripts/preprocess.py
```

Crops and resizes images to 128×128. Outputs to `processed/images/`.

### 4. Train Model

```bash
python scripts/train.py
```

Training runs in two phases:
1. **Frozen base** — MobileNetV2 weights are frozen, only classification heads train (80 epochs, lr=1e-4)
2. **Fine-tuning** — Top 30 MobileNetV2 layers are unfrozen and trained together (60 epochs, lr=1e-5)

Both phases use early stopping and learning rate reduction on plateau. The data generator deterministically produces 8 variants per image (4 rotations × 2 mirror states) with additional random augmentations (brightness, contrast, saturation, hue, noise, blur, scale, and meeple-occlusion simulation).

Training is seeded (`SEED = 42`) for reproducibility across `random`, `numpy`, and `tensorflow`.

Monitor progress:

```bash
tensorboard --logdir logs
```

Checkpoints are saved to `models/`:
- `best_model.keras` — Best validation loss during training
- `phase1_model.keras` — After frozen base phase
- `final_model.keras` — After fine-tuning

### 5. Evaluate

```bash
python scripts/evaluate.py
```

Generates per-head confusion matrices for detailed error analysis.

### 6. Convert to CoreML

```bash
python scripts/convert_coreml.py
```

Output: `output/CarcassonneTileClassifier.mlpackage` (~6-8 MB with FP16 quantization)

## iOS Integration

### Adding to Xcode

1. Drag `CarcassonneTileClassifier.mlpackage` into your Xcode project
2. Xcode auto-generates Swift interface: `CarcassonneTileClassifier`
3. Use in code:

```swift
import CoreML
import Vision

let model = try CarcassonneTileClassifier(configuration: MLModelConfiguration())
let vnModel = try VNCoreMLModel(for: model.model)

let request = VNCoreMLRequest(model: vnModel) { request, error in
    guard let results = request.results as? [VNClassificationObservation] else { return }
    // Process edge and feature predictions
}
```

### Model Inputs/Outputs

**Input:**
- `tile_image`: 128×128 RGB image (auto-normalized 0-1)

**Outputs:**
- `north_edge`, `east_edge`, `south_edge`, `west_edge`: Softmax probabilities [field, road, city, river]
- `has_shield`, `has_monastery`, `has_separated_cities`: Sigmoid probabilities (threshold: 0.5)

## Project Structure

```
CarcassoneTileClassification/
├── raw_photos/              # Original tile photos
├── scripts/
│   ├── enums.py             # EdgeType and TileFeature enums
│   ├── parse_labels.py      # Extract labels from filenames
│   ├── preprocess.py        # Image preprocessing pipeline
│   ├── generator.py         # Data generator with augmentation
│   ├── model.py             # MobileNetV2 architecture
│   ├── train.py             # Training script
│   ├── evaluate.py          # Model evaluation with confusion matrices
│   ├── convert_coreml.py    # CoreML export
│   ├── extract_tiles_from_yolo.py  # Extract tiles from YOLO OBB detections
│   └── rename_photos.py     # Rename LabelStudio exports to naming convention
├── processed/
│   ├── images/              # Preprocessed 128×128 PNGs
│   └── labels.json          # Parsed labels
├── models/                  # Saved checkpoints (.keras)
├── logs/                    # TensorBoard logs
├── output/                  # Final CoreML model (.mlpackage)
├── requirements.txt         # Python dependencies
├── .gitignore
├── LICENSE                  # MIT License
└── README.md
```

## Model Architecture

```
Input (128×128×3)
    ↓
MobileNetV2 Base (ImageNet pretrained)
    ↓
GlobalAveragePooling2D
    ↓
Dense(256, ReLU) + Dropout(0.3)
    ↓
┌───┴───┬───────┬───────┬───────┬─────────┬───────────┬───────────┐
↓       ↓       ↓       ↓       ↓         ↓           ↓
North   East    South   West    Shield    Monastery   Separated
(softmax×4 outputs + sigmoid×3 outputs)
```

**Training Strategy:**
1. Freeze MobileNetV2 base, train classification heads (80 epochs, lr=1e-4)
2. Unfreeze top 30 layers, fine-tune (60 epochs, lr=1e-5)

## Target Performance

| Output              | Target Accuracy |
|---------------------|-----------------|
| Edge classification | >95%            |
| Shield detection    | >95%            |
| Monastery detection | >98%            |
| Separated cities    | >95%            |

## Troubleshooting

| Issue                         | Solution                                              |
|-------------------------------|-------------------------------------------------------|
| Parse errors on filenames     | Fix filename to match `{N}{E}{S}{W}[mods]` convention |
| Low river edge accuracy       | Fewer samples; handled by automatic class weighting   |
| Overfitting (train >> val)    | Increase dropout or add more augmentation             |
| Separated cities low accuracy | Subtle visual feature; may need more data             |
| CoreML conversion fails       | Use TensorFlow 2.20+ and coremltools 9.x              |

## License

MIT License - see [LICENSE](LICENSE) for details.

Copyright (c) 2025-2026 Peterror

## Acknowledgments

- **MobileNetV2**: Pretrained on ImageNet via TensorFlow/Keras
- **Carcassonne**: Tile designs © Hans im Glück Verlag
- **Dataset**: Manually photographed tiles for this project
