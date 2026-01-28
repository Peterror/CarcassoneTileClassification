"""
Preprocess raw photos: resize any size tiles to 128x128 for model input.
Optionally removes white background before resizing.
"""

import json
import argparse
import numpy as np
from pathlib import Path
from PIL import Image

INPUT_SIZE = 128  # Output size for model


def remove_white_background(img: Image.Image, threshold: int = 200) -> Image.Image:
    """
    Remove white/gray background by detecting the tile area and cropping to it.
    Assumes tile is centered on white/gray background.

    Args:
        img: Input PIL Image
        threshold: Pixel value threshold for considering as "background" (default: 200)
                  Lower values remove more gray colors (e.g., 200 removes light grays)

    Returns:
        Cropped image containing only the tile
    """
    # Convert to numpy array
    img_array = np.array(img)

    # Create mask where all RGB channels are above threshold (white)
    if len(img_array.shape) == 3:
        white_mask = np.all(img_array > threshold, axis=2)
    else:
        white_mask = img_array > threshold

    # Find non-white pixels
    non_white_pixels = np.argwhere(~white_mask)

    if len(non_white_pixels) == 0:
        # No non-white pixels found, return original
        return img

    # Get bounding box
    y_min, x_min = non_white_pixels.min(axis=0)
    y_max, x_max = non_white_pixels.max(axis=0)

    # Crop to bounding box
    cropped = img.crop((x_min, y_min, x_max + 1, y_max + 1))

    # Make it square by padding if needed
    width, height = cropped.size
    size = max(width, height)

    # Create square white canvas
    square_img = Image.new('RGB', (size, size), (255, 255, 255))

    # Paste cropped image in center
    offset_x = (size - width) // 2
    offset_y = (size - height) // 2
    square_img.paste(cropped, (offset_x, offset_y))

    return square_img


def preprocess_image(input_path: Path, output_path: Path, remove_bg: bool = False, bg_threshold: int = 200) -> bool:
    """
    Load, optionally remove white/gray background, and resize to 128x128.

    Args:
        input_path: Source image path
        output_path: Destination path
        remove_bg: Whether to remove background
        bg_threshold: Background threshold value (0-255)

    Returns:
        Success status
    """
    try:
        img = Image.open(input_path).convert('RGB')

        # Remove background if requested
        if remove_bg:
            img = remove_white_background(img, threshold=bg_threshold)

        # Resize to target size
        resized = img.resize((INPUT_SIZE, INPUT_SIZE), Image.LANCZOS)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        resized.save(output_path, 'PNG')
        return True

    except Exception as e:
        print(f"  Error processing {input_path.name}: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description='Preprocess tile images: resize and optionally remove white background',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Default usage (raw_photos -> processed/images)
  python preprocess.py

  # Custom directories
  python preprocess.py --input-dir my_tiles --output-dir processed/my_tiles

  # Remove white/gray background
  python preprocess.py --remove-white-background

  # Remove background with custom threshold (lower = more aggressive)
  python preprocess.py --remove-white-background --bg-threshold 180

  # Full custom
  python preprocess.py --input-dir data/tiles --output-dir data/processed --labels-file data/labels.json --remove-white-background --bg-threshold 200
        """
    )

    parser.add_argument(
        '--input-dir',
        type=str,
        default='raw_photos',
        help='Input directory containing raw tile images (default: raw_photos)'
    )

    parser.add_argument(
        '--output-dir',
        type=str,
        default='processed/images',
        help='Output directory for preprocessed images (default: processed/images)'
    )

    parser.add_argument(
        '--labels-file',
        type=str,
        default='processed/labels.json',
        help='Labels JSON file from parse_labels.py (default: processed/labels.json)'
    )

    parser.add_argument(
        '--remove-white-background',
        action='store_true',
        default=False,
        help='Remove white/gray background from images before resizing (default: False)'
    )

    parser.add_argument(
        '--bg-threshold',
        type=int,
        default=200,
        help='Background removal threshold (0-255). Pixels with all RGB values > threshold are removed. Lower = removes more grays. (default: 200)'
    )

    args = parser.parse_args()

    raw_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir)
    labels_file = Path(args.labels_file)

    # Validate input directory
    if not raw_dir.exists():
        print(f"Error: Input directory '{raw_dir}' does not exist")
        return

    # Check labels file exists
    if not labels_file.exists():
        print(f"Error: Labels file '{labels_file}' not found. Run parse_labels.py first.")
        return

    print(f"Input directory: {raw_dir}")
    print(f"Output directory: {out_dir}")
    print(f"Labels file: {labels_file}")
    print(f"Remove background: {args.remove_white_background}")
    if args.remove_white_background:
        print(f"Background threshold: {args.bg_threshold} (pixels > {args.bg_threshold} are removed)")
    print()

    with open(labels_file) as f:
        labels = json.load(f)

    processed = 0
    failed = 0

    for label in labels:
        fname = label['filename']

        # Handle namespaced filenames (e.g., "expansion/tile.jpg")
        # Extract just the filename part for loading from input dir
        if '/' in fname:
            namespace, base_filename = fname.split('/', 1)
            img_file = raw_dir / base_filename
            # Preserve namespace in output path
            out_path = out_dir / namespace / f"{Path(base_filename).stem}.png"
        else:
            img_file = raw_dir / fname
            out_path = out_dir / f"{Path(fname).stem}.png"

        if not img_file.exists():
            print(f"✗ Missing: {fname}")
            failed += 1
            continue

        if preprocess_image(img_file, out_path, remove_bg=args.remove_white_background, bg_threshold=args.bg_threshold):
            processed += 1
            print(f"✓ {fname:30} -> {out_path.relative_to(out_dir)}")
        else:
            failed += 1

    print(f"\n{'='*50}")
    print(f"Preprocessed: {processed} images")
    print(f"Failed: {failed}")
    print(f"Output directory: {out_dir}")


if __name__ == '__main__':
    main()
