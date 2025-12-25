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
