# Tile Classification Training Plan

This document covers the complete workflow for training the MobileNetV2-based tile classifier: data preparation, model configuration, training, and iOS deployment.

**Training Environment:** Windows PC, RTX 3080, Python + CUDA, TensorFlow/Keras
**Target Platform:** iOS (CoreML)
**Dataset:** 336 photos, 84 tile types (72 base + 12 river)

---

## 1. Dataset Overview

### 1.1 Current Data Structure

```
photos/
├── cccc.jpg           # Full city (all 4 edges city)
├── cccgs.jpg          # 3 city edges + field, with shield
├── cgcgX.jpg          # Opposite cities, separated
├── wcwcX_1.jpeg       # River + separated cities, duplicate #1
├── grgrm.jpg          # Road crossroads with monastery
└── ...                # 336 total images
```

**Naming Convention:** `{N}{E}{S}{W}[modifiers][_duplicateNum].ext`

| Position | Meaning | Values |
|----------|---------|--------|
| 1 | North edge | c, r, w, g |
| 2 | East edge | c, r, w, g |
| 3 | South edge | c, r, w, g |
| 4 | West edge | c, r, w, g |
| 5+ | Modifiers (optional) | s, m, X |
| `_N` | Duplicate counter | `_1`, `_2`, etc. |

**Modifier meanings:**
- `s` = has shield
- `m` = has monastery
- `X` = has separated cities

### 1.2 Enums for Classification

```python
from enum import IntEnum

class EdgeType(IntEnum):
    """Edge classification types - matches iOS EdgeType enum."""
    FIELD = 0   # 'g' - green grass
    ROAD = 1    # 'r' - road/path
    CITY = 2    # 'c' - city walls
    RIVER = 3   # 'w' - water/river

class TileFeature(IntEnum):
    """Binary tile features."""
    SHIELD = 0
    MONASTERY = 1
    SEPARATED_CITIES = 2

# Mapping from filename character to enum
EDGE_CHAR_MAP = {
    'g': EdgeType.FIELD,
    'r': EdgeType.ROAD,
    'c': EdgeType.CITY,
    'w': EdgeType.RIVER
}
```

### 1.3 Photo Characteristics

- **Resolution:** ~3024×3024
- **Background:** White
- **Tile rotation:** Exactly 0°, 90°, 180°, or 270° (no irregular angles)
- **Individual tiles:** One tile per image

---

## 2. Data Preparation Pipeline

### 2.1 Required Tools (All Offline)

| Tool | Purpose | Installation |
|------|---------|--------------|
| **Python 3.10+** | Runtime | Already installed |
| **TensorFlow 2.15+** | Training | `pip install tensorflow` |
| **Pillow** | Image processing | `pip install pillow` |
| **NumPy** | Array operations | `pip install numpy` |
| **coremltools 7.x** | CoreML conversion | `pip install coremltools` |
| **scikit-learn** | Train/val split | `pip install scikit-learn` |

**Install all at once:**
```bash
pip install tensorflow pillow numpy scikit-learn coremltools
```

### 2.2 Directory Structure

```
tile_training/
├── raw_photos/              # Your original 336 photos (copy here)
├── scripts/
│   ├── enums.py             # EdgeType, TileFeature enums
│   ├── parse_labels.py      # Extract labels from filenames
│   ├── preprocess.py        # Resize, normalize images
│   ├── generator.py         # Data generator with augmentation
│   ├── model.py             # Model architecture
│   ├── train.py             # Training script
│   └── convert_coreml.py    # CoreML export
├── processed/
│   ├── images/              # Preprocessed 128x128 images
│   └── labels.json          # Parsed labels
├── models/                  # Saved checkpoints
├── logs/                    # TensorBoard logs
└── output/                  # Final CoreML model
```

### 2.3 Step 1: Enums Definition

**Script: `enums.py`**

```python
"""
Enum definitions for tile classification.
Matches iOS Swift enums for consistency.
"""

from enum import IntEnum

class EdgeType(IntEnum):
    """
    Edge types for tile classification.
    Order matches iOS: field=0, road=1, city=2, river=3
    """
    FIELD = 0   # 'g' in filename
    ROAD = 1    # 'r' in filename
    CITY = 2    # 'c' in filename
    RIVER = 3   # 'w' in filename

    @classmethod
    def from_char(cls, char: str) -> 'EdgeType':
        mapping = {'g': cls.FIELD, 'r': cls.ROAD, 'c': cls.CITY, 'w': cls.RIVER}
        return mapping[char.lower()]

    @property
    def char(self) -> str:
        return ['g', 'r', 'c', 'w'][self.value]


class TileFeature(IntEnum):
    """Binary tile features."""
    SHIELD = 0            # 's' in filename
    MONASTERY = 1         # 'm' in filename
    SEPARATED_CITIES = 2  # 'X' in filename


# Number of classes for model outputs
NUM_EDGE_CLASSES = len(EdgeType)  # 4
NUM_FEATURES = len(TileFeature)   # 3
```

### 2.4 Step 2: Parse Labels from Filenames

**Script: `parse_labels.py`**

```python
"""
Parse tile labels from filename convention.
Example: 'wcwcXm_1.jpeg' -> edges=[river,city,river,city], separated=True, monastery=True

Input: raw_photos/*.jpg, *.jpeg
Output: processed/labels.json
"""

import os
import json
import re
from pathlib import Path
from enums import EdgeType

def parse_filename(filename: str) -> dict:
    """
    Parse filename like 'cccgs_1.jpg' or 'wcwcXm.jpeg'.

    Format: {N}{E}{S}{W}[modifiers][_duplicateNum].ext
    - Positions 1-4: edge types (c/r/w/g)
    - Optional modifiers: s (shield), m (monastery), X (separated)
    - Optional _N: duplicate counter
    """
    stem = Path(filename).stem

    # Remove duplicate counter suffix (e.g., '_1', '_2')
    stem_clean = re.sub(r'_\d+$', '', stem)

    if len(stem_clean) < 4:
        raise ValueError(f"Filename too short: {filename}")

    # First 4 characters are edge codes
    edge_codes = stem_clean[:4].lower()

    # Validate edge codes
    valid_edges = set('crgw')
    for i, char in enumerate(edge_codes):
        if char not in valid_edges:
            raise ValueError(f"Invalid edge char '{char}' at position {i} in {filename}")

    # Remaining characters are modifiers
    modifiers = stem_clean[4:].lower()

    # Parse modifiers (order doesn't matter)
    has_shield = 's' in modifiers
    has_monastery = 'm' in modifiers
    has_separated = 'x' in modifiers

    return {
        'filename': filename,
        'edges': {
            'north': EdgeType.from_char(edge_codes[0]).value,
            'east': EdgeType.from_char(edge_codes[1]).value,
            'south': EdgeType.from_char(edge_codes[2]).value,
            'west': EdgeType.from_char(edge_codes[3]).value
        },
        'has_shield': has_shield,
        'has_monastery': has_monastery,
        'has_separated_cities': has_separated
    }


def main():
    raw_dir = Path('raw_photos')
    output_file = Path('processed/labels.json')
    output_file.parent.mkdir(parents=True, exist_ok=True)

    labels = []
    errors = []

    # Find all image files
    extensions = ['*.jpg', '*.jpeg', '*.JPG', '*.JPEG', '*.png', '*.PNG']
    image_files = []
    for ext in extensions:
        image_files.extend(raw_dir.glob(ext))

    for img_file in sorted(image_files):
        try:
            label = parse_filename(img_file.name)
            labels.append(label)

            # Display parsed info
            edges = label['edges']
            edge_str = ''.join(EdgeType(edges[d]).char for d in ['north', 'east', 'south', 'west'])
            mods = []
            if label['has_shield']: mods.append('shield')
            if label['has_monastery']: mods.append('monastery')
            if label['has_separated_cities']: mods.append('separated')
            mod_str = f" [{', '.join(mods)}]" if mods else ""

            print(f"✓ {img_file.name:30} -> {edge_str.upper()}{mod_str}")

        except Exception as e:
            errors.append((img_file.name, str(e)))
            print(f"✗ {img_file.name}: {e}")

    # Save labels
    with open(output_file, 'w') as f:
        json.dump(labels, f, indent=2)

    # Summary
    print(f"\n{'='*50}")
    print(f"Parsed: {len(labels)} images")
    print(f"Errors: {len(errors)}")
    print(f"Output: {output_file}")

    # Edge distribution
    edge_counts = {e.name: 0 for e in EdgeType}
    for label in labels:
        for direction in ['north', 'east', 'south', 'west']:
            edge_type = EdgeType(label['edges'][direction])
            edge_counts[edge_type.name] += 1

    print(f"\nEdge distribution (total {sum(edge_counts.values())} edges):")
    for name, count in edge_counts.items():
        pct = count / sum(edge_counts.values()) * 100
        print(f"  {name:6}: {count:4} ({pct:5.1f}%)")

    # Feature distribution
    shield_count = sum(1 for l in labels if l['has_shield'])
    monastery_count = sum(1 for l in labels if l['has_monastery'])
    separated_count = sum(1 for l in labels if l['has_separated_cities'])

    print(f"\nFeature distribution:")
    print(f"  Shield:    {shield_count:3} tiles ({shield_count/len(labels)*100:.1f}%)")
    print(f"  Monastery: {monastery_count:3} tiles ({monastery_count/len(labels)*100:.1f}%)")
    print(f"  Separated: {separated_count:3} tiles ({separated_count/len(labels)*100:.1f}%)")

    if errors:
        print(f"\nErrors to fix:")
        for fname, err in errors:
            print(f"  {fname}: {err}")


if __name__ == '__main__':
    main()
```

### 2.5 Step 3: Preprocess Images

**Script: `preprocess.py`**

```python
"""
Preprocess raw photos: detect tile on white background, crop, resize to 128x128.
Photos have tiles at exact 0°/90°/180°/270° rotation.
"""

import json
from pathlib import Path
from PIL import Image
import numpy as np

INPUT_SIZE = 128  # Output size for model


def find_tile_bounds(img: Image.Image, threshold: int = 240) -> tuple:
    """
    Find bounding box of tile on white background.
    Returns (left, top, right, bottom).
    """
    gray = img.convert('L')
    arr = np.array(gray)

    # Find non-white pixels (tile area)
    mask = arr < threshold
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)

    row_indices = np.where(rows)[0]
    col_indices = np.where(cols)[0]

    if len(row_indices) == 0 or len(col_indices) == 0:
        # Fallback: use center crop
        w, h = img.size
        margin = min(w, h) // 10
        return (margin, margin, w - margin, h - margin)

    top, bottom = row_indices[0], row_indices[-1]
    left, right = col_indices[0], col_indices[-1]

    # Add small padding (2% of size)
    w, h = img.size
    padding = int(min(w, h) * 0.02)
    left = max(0, left - padding)
    top = max(0, top - padding)
    right = min(w, right + padding)
    bottom = min(h, bottom + padding)

    return (left, top, right, bottom)


def make_square_crop(img: Image.Image, bounds: tuple) -> Image.Image:
    """
    Crop to bounds and make square (tiles are square).
    Centers the tile if bounds aren't perfectly square.
    """
    left, top, right, bottom = bounds
    cropped = img.crop(bounds)

    w, h = cropped.size
    max_side = max(w, h)

    # Create square white canvas
    square = Image.new('RGB', (max_side, max_side), (255, 255, 255))

    # Paste centered
    paste_x = (max_side - w) // 2
    paste_y = (max_side - h) // 2
    square.paste(cropped, (paste_x, paste_y))

    return square


def preprocess_image(input_path: Path, output_path: Path) -> bool:
    """Load, find bounds, crop square, resize. Returns success status."""
    try:
        img = Image.open(input_path).convert('RGB')

        bounds = find_tile_bounds(img)
        square = make_square_crop(img, bounds)
        resized = square.resize((INPUT_SIZE, INPUT_SIZE), Image.LANCZOS)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        resized.save(output_path, 'PNG')
        return True

    except Exception as e:
        print(f"  Error processing {input_path.name}: {e}")
        return False


def main():
    raw_dir = Path('raw_photos')
    out_dir = Path('processed/images')
    labels_file = Path('processed/labels.json')

    # Check labels file exists
    if not labels_file.exists():
        print(f"Error: Run parse_labels.py first to create {labels_file}")
        return

    with open(labels_file) as f:
        labels = json.load(f)

    filenames = {l['filename'] for l in labels}

    processed = 0
    failed = 0

    for label in labels:
        fname = label['filename']
        img_file = raw_dir / fname

        if not img_file.exists():
            print(f"✗ Missing: {fname}")
            failed += 1
            continue

        out_path = out_dir / f"{img_file.stem}.png"
        if preprocess_image(img_file, out_path):
            processed += 1
            print(f"✓ {fname:30} -> {out_path.name}")
        else:
            failed += 1

    print(f"\n{'='*50}")
    print(f"Preprocessed: {processed} images")
    print(f"Failed: {failed}")
    print(f"Output directory: {out_dir}")


if __name__ == '__main__':
    main()
```

---

## 3. Model Architecture

### 3.1 MobileNetV2 Multi-Head Design

```
Input: 128×128×3 RGB (normalized 0-1)
         │
         ▼
┌─────────────────────────────────┐
│  MobileNetV2 Base               │
│  (ImageNet pretrained)          │
│  include_top=False              │
└─────────────────────────────────┘
         │
         ▼
    GlobalAveragePooling2D
         │
         ▼
    Dense(256, ReLU)
         │
         ▼
    Dropout(0.3)
         │
    ┌────┴────┬────────┬────────┬────────┬────────┬────────┐
    ▼         ▼        ▼        ▼        ▼        ▼        ▼
 Dense(4)  Dense(4) Dense(4) Dense(4) Dense(1) Dense(1) Dense(1)
 softmax   softmax  softmax  softmax  sigmoid  sigmoid  sigmoid
    │         │        │        │        │        │        │
    ▼         ▼        ▼        ▼        ▼        ▼        ▼
  North     East    South    West    Shield  Monastery Separated
```

### 3.2 Model Definition

**Script: `model.py`**

```python
"""
MobileNetV2-based multi-output tile classifier.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import MobileNetV2

from enums import NUM_EDGE_CLASSES, NUM_FEATURES


def create_tile_classifier(
    input_shape: tuple = (128, 128, 3),
    freeze_base: bool = True
) -> tuple[Model, Model]:
    """
    Create MobileNetV2-based multi-output tile classifier.

    Args:
        input_shape: Input image dimensions
        freeze_base: Whether to freeze MobileNetV2 base initially

    Returns:
        (full_model, base_model) - base_model for later unfreezing
    """

    # Input layer
    inputs = keras.Input(shape=input_shape, name='tile_image')

    # MobileNetV2 base (pretrained on ImageNet)
    base_model = MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights='imagenet'
    )
    base_model.trainable = not freeze_base

    # Feature extraction
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name='global_pool')(x)
    x = layers.Dense(256, activation='relu', name='dense_shared')(x)
    x = layers.Dropout(0.3, name='dropout')(x)

    # Edge classification heads (4 classes each: field, road, city, river)
    north_edge = layers.Dense(
        NUM_EDGE_CLASSES, activation='softmax', name='north_edge'
    )(x)
    east_edge = layers.Dense(
        NUM_EDGE_CLASSES, activation='softmax', name='east_edge'
    )(x)
    south_edge = layers.Dense(
        NUM_EDGE_CLASSES, activation='softmax', name='south_edge'
    )(x)
    west_edge = layers.Dense(
        NUM_EDGE_CLASSES, activation='softmax', name='west_edge'
    )(x)

    # Binary feature heads
    has_shield = layers.Dense(
        1, activation='sigmoid', name='has_shield'
    )(x)
    has_monastery = layers.Dense(
        1, activation='sigmoid', name='has_monastery'
    )(x)
    has_separated = layers.Dense(
        1, activation='sigmoid', name='has_separated_cities'
    )(x)

    # Build model
    model = Model(
        inputs=inputs,
        outputs=[
            north_edge, east_edge, south_edge, west_edge,
            has_shield, has_monastery, has_separated
        ],
        name='TileClassifier'
    )

    return model, base_model


def compile_model(model: Model, learning_rate: float = 1e-4) -> None:
    """Compile model with multi-task losses."""

    losses = {
        'north_edge': 'categorical_crossentropy',
        'east_edge': 'categorical_crossentropy',
        'south_edge': 'categorical_crossentropy',
        'west_edge': 'categorical_crossentropy',
        'has_shield': 'binary_crossentropy',
        'has_monastery': 'binary_crossentropy',
        'has_separated_cities': 'binary_crossentropy'
    }

    # Edge losses weighted higher than feature losses
    loss_weights = {
        'north_edge': 1.0,
        'east_edge': 1.0,
        'south_edge': 1.0,
        'west_edge': 1.0,
        'has_shield': 0.5,
        'has_monastery': 0.5,
        'has_separated_cities': 0.5
    }

    metrics = {
        'north_edge': 'accuracy',
        'east_edge': 'accuracy',
        'south_edge': 'accuracy',
        'west_edge': 'accuracy',
        'has_shield': 'accuracy',
        'has_monastery': 'accuracy',
        'has_separated_cities': 'accuracy'
    }

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=losses,
        loss_weights=loss_weights,
        metrics=metrics
    )


if __name__ == '__main__':
    # Test model creation
    model, base = create_tile_classifier()
    model.summary()
    print(f"\nBase model layers: {len(base.layers)}")
    print(f"Total params: {model.count_params():,}")
```

### 3.3 Output Specification

| Output | Shape | Type | Class Mapping |
|--------|-------|------|---------------|
| `north_edge` | (4,) | softmax | [0=field, 1=road, 2=city, 3=river] |
| `east_edge` | (4,) | softmax | [0=field, 1=road, 2=city, 3=river] |
| `south_edge` | (4,) | softmax | [0=field, 1=road, 2=city, 3=river] |
| `west_edge` | (4,) | softmax | [0=field, 1=road, 2=city, 3=river] |
| `has_shield` | (1,) | sigmoid | >0.5 = true |
| `has_monastery` | (1,) | sigmoid | >0.5 = true |
| `has_separated_cities` | (1,) | sigmoid | >0.5 = true |

---

## 4. Data Generator with Augmentation

**Script: `generator.py`**

```python
"""
Data generator with rotation-aware augmentation.
Tiles are photographed at exact 0°/90°/180°/270° rotations.
"""

import numpy as np
from tensorflow import keras
from PIL import Image, ImageEnhance
import json
from pathlib import Path
import random

from enums import EdgeType, NUM_EDGE_CLASSES


class TileDataGenerator(keras.utils.Sequence):
    """
    Custom data generator with rotation-aware augmentation.

    Key feature: When image is rotated 90°, edge labels must be
    rotated correspondingly.
    """

    def __init__(
        self,
        image_dir: Path,
        labels: list,
        batch_size: int = 32,
        input_size: int = 128,
        augment: bool = True,
        shuffle: bool = True
    ):
        self.image_dir = Path(image_dir)
        self.labels = labels
        self.batch_size = batch_size
        self.input_size = input_size
        self.augment = augment
        self.shuffle = shuffle
        self.indices = list(range(len(labels)))

        if shuffle:
            random.shuffle(self.indices)

    def __len__(self):
        return len(self.labels) // self.batch_size

    def __getitem__(self, idx):
        batch_indices = self.indices[idx * self.batch_size:(idx + 1) * self.batch_size]

        images = []
        targets = {
            'north_edge': [], 'east_edge': [], 'south_edge': [], 'west_edge': [],
            'has_shield': [], 'has_monastery': [], 'has_separated_cities': []
        }

        for i in batch_indices:
            label = self._deep_copy_label(self.labels[i])

            # Load image
            img_path = self.image_dir / f"{Path(label['filename']).stem}.png"
            img = Image.open(img_path).convert('RGB')

            # Apply augmentation (modifies label in place)
            if self.augment:
                img, label = self._augment(img, label)

            # Normalize to 0-1
            img_array = np.array(img, dtype=np.float32) / 255.0
            images.append(img_array)

            # Convert edge labels to one-hot
            for direction in ['north', 'east', 'south', 'west']:
                one_hot = np.zeros(NUM_EDGE_CLASSES, dtype=np.float32)
                one_hot[label['edges'][direction]] = 1.0
                targets[f'{direction}_edge'].append(one_hot)

            # Binary features
            targets['has_shield'].append([float(label['has_shield'])])
            targets['has_monastery'].append([float(label['has_monastery'])])
            targets['has_separated_cities'].append([float(label['has_separated_cities'])])

        # Stack into batch arrays
        X = np.stack(images)
        y = {k: np.stack(v) for k, v in targets.items()}

        return X, y

    def _deep_copy_label(self, label: dict) -> dict:
        """Deep copy label dict to avoid modifying original."""
        return {
            'filename': label['filename'],
            'edges': dict(label['edges']),
            'has_shield': label['has_shield'],
            'has_monastery': label['has_monastery'],
            'has_separated_cities': label['has_separated_cities']
        }

    def _augment(self, img: Image.Image, label: dict) -> tuple:
        """
        Apply augmentations with label adjustment.

        Augmentations:
        - 90° rotations (with label rotation)
        - Horizontal/vertical flip (with label swap)
        - Brightness/contrast variation
        - Small rotation for noise robustness
        """

        # Random 90° rotation (0, 90, 180, or 270 degrees)
        rotation_steps = random.randint(0, 3)
        if rotation_steps > 0:
            # PIL rotates counterclockwise, we want clockwise effect on labels
            img = img.rotate(-90 * rotation_steps, expand=False)
            label = self._rotate_labels_cw(label, rotation_steps)

        # Random horizontal flip (50% chance)
        if random.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            label = self._flip_labels_horizontal(label)

        # Random vertical flip (50% chance)
        if random.random() < 0.5:
            img = img.transpose(Image.FLIP_TOP_BOTTOM)
            label = self._flip_labels_vertical(label)

        # Brightness variation (80% to 120%)
        if random.random() < 0.5:
            factor = random.uniform(0.8, 1.2)
            img = ImageEnhance.Brightness(img).enhance(factor)

        # Contrast variation (85% to 115%)
        if random.random() < 0.5:
            factor = random.uniform(0.85, 1.15)
            img = ImageEnhance.Contrast(img).enhance(factor)

        # Small rotation for noise robustness (±3°)
        # This doesn't affect labels since it's minor
        if random.random() < 0.3:
            angle = random.uniform(-3, 3)
            img = img.rotate(angle, expand=False, fillcolor=(255, 255, 255))

        return img, label

    def _rotate_labels_cw(self, label: dict, steps: int) -> dict:
        """
        Rotate edge labels clockwise by 90° * steps.

        When image rotates 90° CW:
        - What was North is now East
        - What was East is now South
        - What was South is now West
        - What was West is now North
        """
        edges = label['edges']

        for _ in range(steps):
            edges = {
                'north': edges['west'],
                'east': edges['north'],
                'south': edges['east'],
                'west': edges['south']
            }

        return {**label, 'edges': edges}

    def _flip_labels_horizontal(self, label: dict) -> dict:
        """Swap east and west edges for horizontal flip."""
        edges = label['edges']
        return {
            **label,
            'edges': {
                'north': edges['north'],
                'east': edges['west'],
                'south': edges['south'],
                'west': edges['east']
            }
        }

    def _flip_labels_vertical(self, label: dict) -> dict:
        """Swap north and south edges for vertical flip."""
        edges = label['edges']
        return {
            **label,
            'edges': {
                'north': edges['south'],
                'east': edges['east'],
                'south': edges['north'],
                'west': edges['west']
            }
        }

    def on_epoch_end(self):
        """Shuffle indices at end of each epoch."""
        if self.shuffle:
            random.shuffle(self.indices)
```

---

## 5. Training Configuration

### 5.1 Training Script

**Script: `train.py`**

```python
"""
Training script for tile classifier.
Two-phase training: frozen base, then fine-tuning.
"""

import json
from pathlib import Path
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras

from enums import EdgeType
from model import create_tile_classifier, compile_model
from generator import TileDataGenerator


def calculate_class_weights(labels: list) -> dict:
    """
    Calculate class weights for edge types to handle imbalance.
    Returns weights for categorical crossentropy.
    """
    edge_counts = {e: 0 for e in range(len(EdgeType))}

    for label in labels:
        for direction in ['north', 'east', 'south', 'west']:
            edge_type = label['edges'][direction]
            edge_counts[edge_type] += 1

    total = sum(edge_counts.values())
    n_classes = len(EdgeType)

    # Inverse frequency weighting
    weights = {
        i: total / (n_classes * count) if count > 0 else 1.0
        for i, count in edge_counts.items()
    }

    print("Edge class weights:")
    for edge_type in EdgeType:
        print(f"  {edge_type.name}: {weights[edge_type.value]:.3f}")

    return weights


def main():
    # Configuration
    BATCH_SIZE = 32
    EPOCHS_PHASE1 = 30  # Frozen base
    EPOCHS_PHASE2 = 20  # Fine-tuning
    LEARNING_RATE_PHASE1 = 1e-4
    LEARNING_RATE_PHASE2 = 1e-5
    VALIDATION_SPLIT = 0.2

    # Paths
    labels_file = Path('processed/labels.json')
    image_dir = Path('processed/images')
    model_dir = Path('models')
    log_dir = Path('logs')

    model_dir.mkdir(exist_ok=True)
    log_dir.mkdir(exist_ok=True)

    # Load labels
    with open(labels_file) as f:
        all_labels = json.load(f)

    print(f"Total samples: {len(all_labels)}")

    # Train/validation split (stratified by edge combinations would be ideal,
    # but random split is acceptable for this dataset size)
    train_labels, val_labels = train_test_split(
        all_labels,
        test_size=VALIDATION_SPLIT,
        random_state=42
    )
    print(f"Train: {len(train_labels)}, Validation: {len(val_labels)}")

    # Calculate class weights for imbalanced edges
    class_weights = calculate_class_weights(train_labels)

    # Create data generators
    train_gen = TileDataGenerator(
        image_dir=image_dir,
        labels=train_labels,
        batch_size=BATCH_SIZE,
        augment=True,
        shuffle=True
    )

    val_gen = TileDataGenerator(
        image_dir=image_dir,
        labels=val_labels,
        batch_size=BATCH_SIZE,
        augment=False,
        shuffle=False
    )

    # Create model with frozen base
    print("\nCreating model...")
    model, base_model = create_tile_classifier(freeze_base=True)
    compile_model(model, learning_rate=LEARNING_RATE_PHASE1)
    model.summary()

    # Callbacks
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            str(model_dir / 'best_model.keras'),
            monitor='val_loss',
            save_best_only=True,
            verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        ),
        keras.callbacks.TensorBoard(
            log_dir=str(log_dir),
            histogram_freq=1
        )
    ]

    # =============================================
    # Phase 1: Train with frozen MobileNetV2 base
    # =============================================
    print("\n" + "=" * 60)
    print("PHASE 1: Training with frozen MobileNetV2 base")
    print("=" * 60)

    history1 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS_PHASE1,
        callbacks=callbacks,
        verbose=1
    )

    # Save phase 1 checkpoint
    model.save(model_dir / 'phase1_model.keras')

    # =============================================
    # Phase 2: Fine-tune top layers of base model
    # =============================================
    print("\n" + "=" * 60)
    print("PHASE 2: Fine-tuning top layers of MobileNetV2")
    print("=" * 60)

    # Unfreeze last 30 layers of MobileNetV2
    base_model.trainable = True
    for layer in base_model.layers[:-30]:
        layer.trainable = False

    trainable_count = sum(1 for layer in base_model.layers if layer.trainable)
    print(f"Unfroze {trainable_count} layers for fine-tuning")

    # Recompile with lower learning rate
    compile_model(model, learning_rate=LEARNING_RATE_PHASE2)

    # Reset early stopping patience
    callbacks[1] = keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True,
        verbose=1
    )

    history2 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS_PHASE2,
        callbacks=callbacks,
        verbose=1
    )

    # =============================================
    # Final evaluation and save
    # =============================================
    print("\n" + "=" * 60)
    print("FINAL EVALUATION")
    print("=" * 60)

    results = model.evaluate(val_gen, verbose=1)
    metrics = dict(zip(model.metrics_names, results))

    print(f"\nOverall loss: {metrics['loss']:.4f}")
    print(f"\nEdge Accuracies:")
    print(f"  North: {metrics['north_edge_accuracy']:.2%}")
    print(f"  East:  {metrics['east_edge_accuracy']:.2%}")
    print(f"  South: {metrics['south_edge_accuracy']:.2%}")
    print(f"  West:  {metrics['west_edge_accuracy']:.2%}")
    print(f"\nFeature Accuracies:")
    print(f"  Shield:    {metrics['has_shield_accuracy']:.2%}")
    print(f"  Monastery: {metrics['has_monastery_accuracy']:.2%}")
    print(f"  Separated: {metrics['has_separated_cities_accuracy']:.2%}")

    # Save final model
    model.save(model_dir / 'final_model.keras')
    print(f"\nFinal model saved to {model_dir / 'final_model.keras'}")


if __name__ == '__main__':
    main()
```

### 5.2 Training Hyperparameters Summary

| Parameter | Phase 1 (Frozen) | Phase 2 (Fine-tune) |
|-----------|------------------|---------------------|
| Learning rate | 1e-4 | 1e-5 |
| Epochs (max) | 30 | 20 |
| Batch size | 32 | 32 |
| Base model | Frozen | Top 30 layers trainable |
| Early stopping patience | 10 epochs | 10 epochs |

### 5.3 RTX 3080 Performance Notes

- **Batch size 32:** Fits easily in 10GB VRAM (~2GB usage)
- **Batch size 64:** Optional, faster training
- **Expected time:** ~10-20 minutes total for both phases
- **TensorBoard:** Monitor via `tensorboard --logdir logs`

---

## 6. CoreML Conversion

**Script: `convert_coreml.py`**

```python
"""
Convert trained Keras model to CoreML for iOS deployment.
"""

import coremltools as ct
from tensorflow import keras
from pathlib import Path


def convert_to_coreml(
    keras_model_path: Path,
    output_path: Path,
    quantize: bool = True
) -> None:
    """
    Convert Keras model to CoreML with proper configuration.

    Args:
        keras_model_path: Path to .keras model
        output_path: Path for .mlpackage output
        quantize: Whether to use FP16 quantization
    """

    print(f"Loading Keras model from {keras_model_path}")
    model = keras.models.load_model(keras_model_path)

    # Define input as image type
    image_input = ct.ImageType(
        name="tile_image",
        shape=(1, 128, 128, 3),
        scale=1/255.0,  # Normalize 0-255 to 0-1
        color_layout=ct.colorlayout.RGB
    )

    # Conversion settings
    print("Converting to CoreML...")
    mlmodel = ct.convert(
        model,
        inputs=[image_input],
        minimum_deployment_target=ct.target.iOS17,
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16 if quantize else ct.precision.FLOAT32
    )

    # Add metadata
    mlmodel.author = "CarcassoneAR"
    mlmodel.short_description = "Classifies Carcassonne tile edges and features"
    mlmodel.version = "1.0"

    # Add output descriptions
    spec = mlmodel.get_spec()

    # Note: Output names may vary. Check with:
    # print([o.name for o in spec.description.output])

    # Save model
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mlmodel.save(str(output_path))

    # Report size
    if output_path.exists():
        # For mlpackage, calculate total size
        total_size = sum(
            f.stat().st_size
            for f in output_path.rglob('*')
            if f.is_file()
        )
        print(f"\nCoreML model saved to {output_path}")
        print(f"Model size: {total_size / 1024 / 1024:.2f} MB")
    else:
        print(f"\nCoreML model saved to {output_path}")


def main():
    keras_path = Path('models/final_model.keras')
    coreml_path = Path('output/CarcassonneTileClassifier.mlpackage')

    if not keras_path.exists():
        print(f"Error: Keras model not found at {keras_path}")
        print("Run train.py first.")
        return

    convert_to_coreml(
        keras_path,
        coreml_path,
        quantize=True  # FP16 for smaller size
    )

    print("\nNext steps:")
    print("1. Copy .mlpackage to your Xcode project")
    print("2. Xcode will auto-generate Swift interface")
    print("3. Use CarcassonneTileClassifier class in code")


if __name__ == '__main__':
    main()
```

### 6.1 Expected Model Sizes

| Precision | Approximate Size |
|-----------|------------------|
| Float32   | ~12-15 MB |
| Float16   | ~6-8 MB |

---

## 7. Target Metrics

| Output | Target Accuracy | Minimum Acceptable |
|--------|-----------------|-------------------|
| Edge classification (each) | >95% | >90% |
| has_shield | >95% | >90% |
| has_monastery | >98% | >95% |
| has_separated_cities | >90% | >85% |

**Common issues to watch:**
- River edges may underperform (fewer samples)
- Separated cities is the hardest feature (subtle visual difference)

---

## 8. Execution Checklist

### Setup (One-time)

```bash
# Create directory structure
mkdir -p tile_training/{raw_photos,scripts,processed/images,models,logs,output}

# Copy scripts to tile_training/scripts/
# Copy your photos to tile_training/raw_photos/

# Install dependencies
pip install tensorflow pillow numpy scikit-learn coremltools

# Verify GPU
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

### Training Workflow

```bash
cd tile_training

# Step 1: Parse labels from filenames
python scripts/parse_labels.py
# -> Check output, fix any filename errors

# Step 2: Preprocess images
python scripts/preprocess.py
# -> Verify processed/images/ has 336 PNGs

# Step 3: Train model
python scripts/train.py
# -> Monitor TensorBoard: tensorboard --logdir logs

# Step 4: Convert to CoreML
python scripts/convert_coreml.py
# -> Copy output/CarcassonneTileClassifier.mlpackage to Xcode
```

### Validation Checklist

- [ ] All 336 images parsed without errors
- [ ] Edge distribution logged (check for severe imbalance)
- [ ] Preprocessed images look correct (spot check ~10)
- [ ] Training reaches >90% validation accuracy on edges
- [ ] No severe overfitting (train acc ≈ val acc)
- [ ] CoreML model loads in Xcode without errors

---

## 9. Troubleshooting

| Issue | Likely Cause | Solution |
|-------|--------------|----------|
| Parse errors on filenames | Typo in filename | Fix filename to match convention |
| Low accuracy on river edges | Class imbalance (fewer river tiles) | Add class weights (calculated automatically) |
| Overfitting (train >> val) | Small dataset | More augmentation, increase dropout |
| Separated cities accuracy low | Subtle visual feature | May need more training data or higher resolution |
| CoreML conversion fails | TF/Keras version mismatch | Use TF 2.15+, coremltools 7.x |
| Model too large | FP32 weights | Use FP16 quantization |

---

*Plan Version: 1.0*
*Created: December 2025*
