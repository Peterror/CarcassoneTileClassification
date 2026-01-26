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

        # All flips disabled - combined with rotations they confuse E/W distinction
        # # Random horizontal flip (50% chance)
        # if random.random() < 0.5:
        #     img = img.transpose(Image.FLIP_LEFT_RIGHT)
        #     label = self._flip_labels_horizontal(label)

        # # Random vertical flip (50% chance)
        # if random.random() < 0.5:
        #     img = img.transpose(Image.FLIP_TOP_BOTTOM)
        #     label = self._flip_labels_vertical(label)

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
