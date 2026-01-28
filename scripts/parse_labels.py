"""
Parse tile labels from filename convention.
Example: 'wcwcXm_1.jpeg' -> edges=[river,city,river,city], separated=True, monastery=True

Input: raw_photos/*.jpg, *.jpeg (configurable)
Output: processed/labels.json (configurable)
"""

import os
import json
import re
import argparse
from pathlib import Path
from enums import EdgeType

def parse_filename(filename: str, namespace: str = None) -> dict:
    """
    Parse filename like 'cccgs_1.jpg' or 'wcwcXm.jpeg'.

    Format: {N}{E}{S}{W}[modifiers][_duplicateNum].ext
    - Positions 1-4: edge types (c/r/w/g)
    - Optional modifiers: s (shield), m (monastery), X (separated)
    - Optional _N: duplicate counter

    Args:
        filename: Image filename
        namespace: Optional namespace to prepend to filename (e.g., "expansion")

    Returns:
        Label dictionary with filename in format "namespace/filename" if namespace provided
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

    # Add namespace to filename if provided
    namespaced_filename = f"{namespace}/{filename}" if namespace else filename

    return {
        'filename': namespaced_filename,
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
    parser = argparse.ArgumentParser(
        description='Parse tile labels from filename convention',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Default usage (raw_photos -> processed/labels.json)
  python parse_labels.py

  # Custom input directory
  python parse_labels.py --input-dir raw_photos_new

  # Custom output file
  python parse_labels.py --output-file my_labels.json

  # With namespace (useful for organizing multiple data sources)
  python parse_labels.py --namespace expansion

  # Full custom
  python parse_labels.py --input-dir data/tiles --output-file data/labels.json --namespace expansion
        """
    )

    parser.add_argument(
        '--input-dir',
        type=str,
        default='raw_photos',
        help='Input directory containing tile images (default: raw_photos)'
    )

    parser.add_argument(
        '--output-file',
        type=str,
        default='processed/labels.json',
        help='Output JSON file path (default: processed/labels.json)'
    )

    parser.add_argument(
        '--namespace',
        type=str,
        default=None,
        help='Namespace to prepend to filenames (e.g., "expansion" -> "expansion/tile.jpg")'
    )

    args = parser.parse_args()

    raw_dir = Path(args.input_dir)
    output_file = Path(args.output_file)
    namespace = args.namespace
    output_file.parent.mkdir(parents=True, exist_ok=True)

    # Validate input directory
    if not raw_dir.exists():
        print(f"Error: Input directory '{raw_dir}' does not exist")
        return

    if not raw_dir.is_dir():
        print(f"Error: '{raw_dir}' is not a directory")
        return

    print(f"Input directory: {raw_dir}")
    print(f"Output file: {output_file}")
    if namespace:
        print(f"Namespace: {namespace}")
    print()

    labels = []
    errors = []

    # Find all image files
    extensions = ['*.jpg', '*.jpeg', '*.JPG', '*.JPEG', '*.png', '*.PNG']
    image_files = []
    for ext in extensions:
        image_files.extend(raw_dir.glob(ext))

    if not image_files:
        print(f"Warning: No image files found in {raw_dir}")
        return

    for img_file in sorted(image_files):
        try:
            label = parse_filename(img_file.name, namespace=namespace)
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

    if not labels:
        print("\nNo valid labels found. Exiting.")
        return

    # Edge distribution
    edge_counts = {e.name: 0 for e in EdgeType}
    for label in labels:
        for direction in ['north', 'east', 'south', 'west']:
            edge_type = EdgeType(label['edges'][direction])
            edge_counts[edge_type.name] += 1

    total_edges = sum(edge_counts.values())
    print(f"\nEdge distribution (total {total_edges} edges):")
    for name, count in edge_counts.items():
        pct = count / total_edges * 100 if total_edges > 0 else 0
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
