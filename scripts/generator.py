"""
Data generator with deterministic mirroring and rotation-aware augmentation.
Each image produces 4x variants via 90° rotations and 2x via horizontal mirror,
yielding 8x effective dataset size.
"""

import numpy as np
from tensorflow import keras
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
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

        # Preload all images into memory (<1GB for 749x8 128×128 images)
        self._image_cache = {}
        for label in labels:
            filename = label['filename']
            # Handle namespaced filenames (e.g., "expansion/tile.jpg" -> "expansion/tile.png")
            if '/' in filename:
                namespace, base_filename = filename.split('/', 1)
                cache_key = f"{namespace}/{Path(base_filename).stem}"
                img_path = self.image_dir / namespace / f"{Path(base_filename).stem}.png"
            else:
                cache_key = Path(filename).stem
                img_path = self.image_dir / f"{cache_key}.png"

            if cache_key not in self._image_cache:
                self._image_cache[cache_key] = Image.open(img_path).convert('RGB')
        print(f"Cached {len(self._image_cache)} images in memory")

        # Each image produces 8 variants: 4 rotations x 2 mirror states
        self.indices = []
        for i in range(len(labels)):
            for rotation in range(4):
                self.indices.append((i, False, rotation))  # Original
                self.indices.append((i, True, rotation))   # Mirrored

        if shuffle:
            random.shuffle(self.indices)

    def __len__(self):
        return len(self.indices) // self.batch_size

    def __getitem__(self, idx):
        batch_indices = self.indices[idx * self.batch_size:(idx + 1) * self.batch_size]

        images = []
        targets = {
            'north_edge': [], 'east_edge': [], 'south_edge': [], 'west_edge': [],
            'has_shield': [], 'has_monastery': [], 'has_separated_cities': []
        }

        for i, mirror, rotation in batch_indices:
            label = self._deep_copy_label(self.labels[i])

            # Load image from cache (handle namespaced filenames)
            filename = label['filename']
            if '/' in filename:
                namespace, base_filename = filename.split('/', 1)
                cache_key = f"{namespace}/{Path(base_filename).stem}"
            else:
                cache_key = Path(filename).stem

            img = self._image_cache[cache_key].copy()

            # Deterministic horizontal mirror
            if mirror:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
                label = self._flip_labels_horizontal(label)

            # Deterministic 90° rotation
            if rotation > 0:
                img = img.rotate(-90 * rotation, expand=False)
                label = self._rotate_labels_cw(label, rotation)

            # Apply remaining augmentations (brightness, contrast, small rotation)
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
        Apply random augmentations for environmental variance.
        90° rotations and mirroring are handled deterministically in __getitem__.

        Order matters: meeple occlusion is applied first so color variations
        affect the meeple too, making it look more natural.
        """

        # Random erasing (simulates pawn/meeple occlusion) - FIRST, so color variations affect it
        if random.random() < 0.5:
            img = self._random_erase(img)

        # Brightness variation (80% to 120%)
        if random.random() < 0.5:
            factor = random.uniform(0.8, 1.2)
            img = ImageEnhance.Brightness(img).enhance(factor)

        # Contrast variation (85% to 115%)
        if random.random() < 0.5:
            factor = random.uniform(0.85, 1.15)
            img = ImageEnhance.Contrast(img).enhance(factor)

        # Saturation variation (70% to 130%)
        if random.random() < 0.4:
            factor = random.uniform(0.7, 1.3)
            img = ImageEnhance.Color(img).enhance(factor)

        # Hue shift (±10 in 0-255 HSV space, ~±14°)
        if random.random() < 0.3:
            img_hsv = np.array(img.convert('HSV'))
            shift = random.randint(-10, 10)
            img_hsv[:, :, 0] = (img_hsv[:, :, 0].astype(int) + shift) % 256
            img = Image.fromarray(img_hsv, 'HSV').convert('RGB')

        # Gaussian noise (simulates camera sensor noise in indoor lighting)
        if random.random() < 0.3:
            img_array = np.array(img, dtype=np.float32)
            sigma = random.uniform(5, 15)
            noise = np.random.normal(0, sigma, img_array.shape)
            img = Image.fromarray(np.clip(img_array + noise, 0, 255).astype(np.uint8))

        # Gaussian blur (slight focus softness)
        if random.random() < 0.2:
            radius = random.uniform(0.5, 1.0)
            img = img.filter(ImageFilter.GaussianBlur(radius=radius))

        # Scale/crop variation (simulates imperfect YOLO crop, ±10%)
        if random.random() < 0.3:
            w, h = img.size
            scale = random.uniform(0.9, 1.1)
            new_w, new_h = int(w * scale), int(h * scale)
            img = img.resize((new_w, new_h), Image.BILINEAR)
            if scale > 1.0:
                left = (new_w - w) // 2
                top = (new_h - h) // 2
                img = img.crop((left, top, left + w, top + h))
            else:
                padded = Image.new('RGB', (w, h), (255, 255, 255))
                padded.paste(img, ((w - new_w) // 2, (h - new_h) // 2))
                img = padded

        # Small rotation for noise robustness (±3°)
        if random.random() < 0.3:
            angle = random.uniform(-3, 3)
            img = img.rotate(angle, expand=False, fillcolor=(255, 255, 255))

        return img, label

    def _random_erase(self, img: Image.Image) -> Image.Image:
        """Simulate pawn occlusion with 1-2 colored rectangles."""
        img = img.copy()
        draw = ImageDraw.Draw(img)
        w, h = img.size

        meeple_colors = [
            (200, 30, 30),   # Red
            (30, 80, 200),   # Blue
            (220, 200, 30),  # Yellow
            (30, 160, 50),   # Green
            (40, 40, 40),    # Black
        ]

        area_ratio = random.uniform(0.10, 0.20)
        erase_size = int((w * h * area_ratio) ** 0.5)
        x1 = random.randint(0, w - erase_size)
        y1 = random.randint(0, h - erase_size)
        draw.rectangle([x1, y1, x1 + erase_size, y1 + erase_size],
                       fill=random.choice(meeple_colors))

        return img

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

    def on_epoch_end(self):
        """Shuffle indices at end of each epoch."""
        if self.shuffle:
            random.shuffle(self.indices)
