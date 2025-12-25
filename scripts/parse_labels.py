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
