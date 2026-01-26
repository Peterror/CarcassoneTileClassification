"""
Preprocess raw photos: resize 256x256 tiles to 128x128 for model input.
Raw photos are already full square tiles with no background.
"""

import json
from pathlib import Path
from PIL import Image

INPUT_SIZE = 128  # Output size for model


def preprocess_image(input_path: Path, output_path: Path) -> bool:
    """Load and resize to 128x128. Returns success status."""
    try:
        img = Image.open(input_path).convert('RGB')
        resized = img.resize((INPUT_SIZE, INPUT_SIZE), Image.LANCZOS)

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
