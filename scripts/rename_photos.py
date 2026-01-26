#!/usr/bin/env python3
"""
Renames raw photo files to project naming convention: {N}{E}{S}{W}[modifiers]_{id}.ext

Example: 5da0892b-IMG_1175_1.jpg -> grcr_15.jpg
"""

import json
import os
from pathlib import Path
from collections import defaultdict


def extract_filename_from_path(image_path: str) -> str:
    """
    Extract filename from annotation path.
    Example: /data/upload/3/34257c0d-5da0892b-IMG_1175_1.jpg -> 5da0892b-IMG_1175_1.jpg

    Extracts everything after last '/', then skips the first hash before the first '-'.
    """
    filename = image_path.split('/')[-1]
    parts = filename.split('-', 1)  # Split on first '-' only
    if len(parts) > 1:
        return parts[1]  # Skip first hash
    return filename


def build_new_filename(annotation: dict) -> str:
    """
    Build new filename according to project convention.
    Format: {N}{E}{S}{W}[modifiers]_{id}.ext

    Edges: g=field, r=road, c=city, w=river
    Modifiers: s=shield, m=monastery, X=separated
    """
    # Extract edges in NESW order
    edges = (
        annotation['north_edge'] +
        annotation['east_edge'] +
        annotation['south_edge'] +
        annotation['west_edge']
    )

    # Build modifiers
    modifiers = ''
    if annotation.get('has_shield') != 'no':
        modifiers += 's'
    if annotation.get('has_monastery') != 'no':
        modifiers += 'm'
    if annotation.get('has_separated_cities') != 'no':
        modifiers += 'X'

    # Get annotation ID
    annotation_id = annotation['id']

    # Combine
    return f"{edges}{modifiers}_{annotation_id}"


def main():
    # Paths
    raw_photos_dir = Path(__file__).parent.parent / 'raw_photos'
    annotations_file = raw_photos_dir / 'annotations.json'

    # Load annotations
    print(f"Loading annotations from {annotations_file}...")
    with open(annotations_file, 'r') as f:
        annotations = json.load(f)

    print(f"Found {len(annotations)} annotations")

    # Track source filenames to detect duplicates
    source_filename_count = defaultdict(int)

    # Process each annotation
    renamed_count = 0
    not_found_count = 0

    for annotation in annotations:
        # Extract original filename
        original_filename = extract_filename_from_path(annotation['image'])
        source_filename_count[original_filename] += 1

        # Find the file in raw_photos
        original_path = raw_photos_dir / original_filename

        if not original_path.exists():
            print(f"⚠️  File not found: {original_filename}")
            not_found_count += 1
            continue

        # Get file extension
        extension = original_path.suffix  # Includes the dot (e.g., '.jpg')

        # Build new filename
        new_name_base = build_new_filename(annotation)
        new_filename = new_name_base + extension
        new_path = raw_photos_dir / new_filename

        # Check if target already exists
        if new_path.exists() and new_path != original_path:
            print(f"⚠️  Target already exists: {new_filename} (skipping {original_filename})")
            continue

        # Rename the file
        original_path.rename(new_path)
        print(f"✓ Renamed: {original_filename} -> {new_filename}")
        renamed_count += 1

    # Check for duplicate source filenames
    print("\n" + "="*70)
    duplicates = {k: v for k, v in source_filename_count.items() if v > 1}
    if duplicates:
        print(f"⚠️  WARNING: {len(duplicates)} files have multiple annotations:")
        for filename, count in sorted(duplicates.items()):
            print(f"   {filename}: {count} annotations")
    else:
        print("✓ No duplicate source filenames detected")

    # Summary
    print("="*70)
    print(f"Summary:")
    print(f"  Renamed: {renamed_count}")
    print(f"  Not found: {not_found_count}")
    print(f"  Total annotations: {len(annotations)}")


if __name__ == '__main__':
    main()
