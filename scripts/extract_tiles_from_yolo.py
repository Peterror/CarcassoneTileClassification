"""
Extract individual Carcassonne tiles from YOLO OBB detections with grid rotation correction.

Reads YOLO OBB format labels (class x1 y1 x2 y2 x3 y3 x4 y4) and extracts each detected
tile into a separate image file. Applies grid rotation correction to handle camera angle
variations by analyzing neighbor angles and aligning the grid with coordinate axes.

Input: YOLO dataset directory (contains images/ and labels/ subdirectories)
Output: Individual tile images (source_1.jpg, source_2.jpg, ...) + metadata.json
"""

import json
import argparse
from pathlib import Path
from typing import Tuple, List, Dict, Optional
from collections import defaultdict
from datetime import datetime

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import cv2


# Distance thresholds (squared) relative to grid spacing squared
MAX_NEIGHBOR_DIST_SQ_FACTOR = 1.25 * 1.25  # (1.25d)² - excludes diagonals at √2 * d
MIN_NEIGHBOR_DIST_SQ_FACTOR = 0.5 * 0.5    # (0.5d)² - excludes noise/duplicates

# Histogram configuration
ANGLE_BIN_COUNT = 18  # 90° / 18 = 5° precision
ANGLE_RANGE = (0, np.pi / 2)  # Grid has 90° symmetry


def estimate_grid_spacing_sq(points: np.ndarray) -> float:
    """Estimate grid spacing squared as median of nearest-neighbor distances squared."""
    n = len(points)
    nearest_distances_sq = []

    for i in range(n):
        min_dist_sq = float('inf')
        for j in range(n):
            if i == j:
                continue
            dx = points[j, 0] - points[i, 0]
            dy = points[j, 1] - points[i, 1]
            dist_sq = dx*dx + dy*dy
            min_dist_sq = min(min_dist_sq, dist_sq)
        nearest_distances_sq.append(min_dist_sq)

    return np.median(nearest_distances_sq)


def find_grid_angle(points: np.ndarray) -> float:
    """Find grid orientation with ~5° precision."""
    points = np.asarray(points)
    n = len(points)

    if n < 2:
        return 0.0

    grid_spacing_sq = estimate_grid_spacing_sq(points)
    max_neighbor_dist_sq = grid_spacing_sq * MAX_NEIGHBOR_DIST_SQ_FACTOR
    min_neighbor_dist_sq = grid_spacing_sq * MIN_NEIGHBOR_DIST_SQ_FACTOR

    angles = []

    for i in range(n):
        for j in range(i + 1, n):
            dx = points[j, 0] - points[i, 0]
            dy = points[j, 1] - points[i, 1]
            dist_sq = dx*dx + dy*dy

            if dist_sq > max_neighbor_dist_sq or dist_sq < min_neighbor_dist_sq:
                continue

            angle = np.arctan2(dy, dx)
            angle = angle % ANGLE_RANGE[1]
            angles.append(angle)

    if not angles:
        return 0.0

    hist, edges = np.histogram(angles, bins=ANGLE_BIN_COUNT, range=ANGLE_RANGE)

    peak_bin = np.argmax(hist)
    return (edges[peak_bin] + edges[peak_bin + 1]) / 2


def align_grid(points: np.ndarray) -> Tuple[np.ndarray, float]:
    """Rotate points to align grid with axes."""
    points = np.asarray(points)
    angle = find_grid_angle(points)

    c = np.cos(-angle)
    s = np.sin(-angle)

    rotated = np.empty_like(points)
    rotated[:, 0] = points[:, 0] * c - points[:, 1] * s
    rotated[:, 1] = points[:, 0] * s + points[:, 1] * c

    return rotated, angle


def parse_obb_line(line: str) -> Optional[Tuple[int, np.ndarray]]:
    """
    Parse single YOLO OBB annotation line.

    Args:
        line: Text line from label file (class_id x1 y1 x2 y2 x3 y3 x4 y4)

    Returns:
        Tuple of (class_id, coords) where coords is np.array shape [4,2], or None if invalid
    """
    try:
        parts = line.strip().split()
        if len(parts) != 9:
            return None

        class_id = int(parts[0])
        coords = np.array([float(x) for x in parts[1:]])
        coords = coords.reshape((4, 2))  # 4 corners, (x, y) each

        return (class_id, coords)

    except (ValueError, IndexError):
        return None


def load_yolo_obb_labels(labels_dir: Path) -> Dict[str, List[Tuple[int, np.ndarray]]]:
    """
    Load all YOLO OBB label files from directory.

    Args:
        labels_dir: Directory containing .txt label files

    Returns:
        Dict mapping image filename to list of (class_id, coords) tuples
    """
    labels_dict = {}

    for label_file in sorted(labels_dir.glob('*.txt')):
        obbs = []

        with open(label_file, 'r') as f:
            for line_num, line in enumerate(f, 1):
                parsed = parse_obb_line(line)
                if parsed is not None:
                    obbs.append(parsed)
                elif line.strip():  # Only warn for non-empty lines
                    print(f"  Warning: Invalid OBB line {line_num} in {label_file.name}")

        if obbs:
            # Map to image filename (same stem, different extension)
            labels_dict[label_file.stem] = obbs

    return labels_dict


def compute_tile_centers(obbs: List[Tuple[int, np.ndarray]]) -> np.ndarray:
    """
    Compute center points of all OBB tiles.

    Args:
        obbs: List of (class_id, coords) tuples where coords is [4,2]

    Returns:
        np.array shape [N, 2] of center coordinates
    """
    centers = []
    for class_id, coords in obbs:
        center = np.mean(coords, axis=0)
        centers.append(center)

    return np.array(centers)


def rotate_obb_coordinates(obbs: List[Tuple[int, np.ndarray]], angle_rad: float,
                          original_size: Tuple[int, int],
                          rotated_size: Tuple[int, int]) -> List[Tuple[int, np.ndarray]]:
    """
    Rotate OBB coordinates to match rotated image.

    Args:
        obbs: List of (class_id, coords) with normalized coordinates
        angle_rad: Rotation angle in radians
        original_size: Original image (width, height)
        rotated_size: Rotated image (width, height) after expansion

    Returns:
        List of (class_id, rotated_coords) with normalized coordinates
    """
    orig_w, orig_h = original_size
    rot_w, rot_h = rotated_size

    # Rotation matrix for -angle (opposite of image rotation)
    c = np.cos(-angle_rad)
    s = np.sin(-angle_rad)
    rotation_matrix = np.array([[c, -s], [s, c]])

    rotated_obbs = []

    for class_id, coords in obbs:
        # Denormalize to pixel coordinates
        pixel_coords = coords.copy()
        pixel_coords[:, 0] *= orig_w
        pixel_coords[:, 1] *= orig_h

        # Translate to origin (center of original image)
        center = np.array([orig_w / 2, orig_h / 2])
        centered_coords = pixel_coords - center

        # Apply rotation
        rotated_pixel_coords = centered_coords @ rotation_matrix.T

        # Translate to new center (rotated image may be larger)
        new_center = np.array([rot_w / 2, rot_h / 2])
        rotated_pixel_coords += new_center

        # Normalize to [0, 1]
        rotated_coords = rotated_pixel_coords.copy()
        rotated_coords[:, 0] /= rot_w
        rotated_coords[:, 1] /= rot_h

        rotated_obbs.append((class_id, rotated_coords))

    return rotated_obbs


def order_obb_corners(coords: np.ndarray) -> np.ndarray:
    """
    Order OBB corners consistently for perspective transform.

    Orders corners as: [top-left, top-right, bottom-right, bottom-left]

    Args:
        coords: OBB corner coordinates [4, 2]

    Returns:
        Ordered corners [4, 2]
    """
    # Compute centroid
    centroid = np.mean(coords, axis=0)

    # Compute angles from centroid to each corner
    angles = np.arctan2(coords[:, 1] - centroid[1], coords[:, 0] - centroid[0])

    # Sort by angle (clockwise from rightmost point)
    sorted_indices = np.argsort(angles)
    sorted_coords = coords[sorted_indices]

    # Find top-left corner (minimum x + y sum)
    sums = sorted_coords[:, 0] + sorted_coords[:, 1]
    top_left_idx = np.argmin(sums)

    # Rotate to start from top-left
    ordered = np.roll(sorted_coords, -top_left_idx, axis=0)

    return ordered


def extract_tile_from_obb(img: Image.Image, coords: np.ndarray,
                         target_size: int = 256) -> Optional[Image.Image]:
    """
    Extract tile using perspective transform from OBB corners.

    Args:
        img: Source PIL Image
        coords: OBB corner coordinates (normalized [0,1]) [4, 2]
        target_size: Output square tile size

    Returns:
        Extracted and square-cropped tile image, or None if extraction fails
    """
    try:
        # Denormalize coordinates to pixel values
        w, h = img.size
        pixel_coords = coords.copy()
        pixel_coords[:, 0] *= w
        pixel_coords[:, 1] *= h

        # Order corners consistently
        ordered_corners = order_obb_corners(pixel_coords).astype(np.float32)

        # Define target square corners
        target_corners = np.array([
            [0, 0],
            [target_size, 0],
            [target_size, target_size],
            [0, target_size]
        ], dtype=np.float32)

        # Compute perspective transform
        matrix = cv2.getPerspectiveTransform(ordered_corners, target_corners)

        # Convert PIL to numpy array for OpenCV
        img_array = np.array(img)

        # Apply warp
        warped = cv2.warpPerspective(img_array, matrix, (target_size, target_size),
                                     borderMode=cv2.BORDER_CONSTANT,
                                     borderValue=(255, 255, 255))

        # Convert back to PIL
        tile_img = Image.fromarray(warped)

        return tile_img

    except Exception as e:
        print(f"  Error extracting tile: {e}")
        return None


def generate_tile_filename(source_stem: str, tile_number: int, ext: str) -> str:
    """
    Generate filename with source image name and tile number.

    Args:
        source_stem: Source image filename stem (without extension)
        tile_number: Tile number (1-indexed)
        ext: File extension (jpg/png)

    Returns:
        Filename string (e.g., "IMG_0001_1.jpg")
    """
    return f"{source_stem}_{tile_number}.{ext}"


def save_visualization(img: Image.Image, obbs: List[Tuple[int, np.ndarray]],
                      angle_deg: float, output_path: Path):
    """
    Save debug visualization showing detected tiles and grid rotation.

    Args:
        img: Rotated source image
        obbs: List of (class_id, coords) with normalized coordinates
        angle_deg: Grid rotation angle in degrees
        output_path: Path to save visualization
    """
    try:
        # Create a copy for drawing
        viz_img = img.copy()
        draw = ImageDraw.Draw(viz_img)

        w, h = img.size

        # Draw each OBB
        for class_id, coords in obbs:
            # Denormalize coordinates
            pixel_coords = coords.copy()
            pixel_coords[:, 0] *= w
            pixel_coords[:, 1] *= h

            # Convert to list of tuples for PIL
            points = [(x, y) for x, y in pixel_coords]
            points.append(points[0])  # Close the polygon

            # Draw OBB outline
            draw.line(points, fill=(0, 255, 0), width=3)

            # Draw corner points
            for x, y in pixel_coords:
                draw.ellipse([(x-5, y-5), (x+5, y+5)], fill=(255, 0, 0))

            # Draw center point
            center = np.mean(pixel_coords, axis=0)
            cx, cy = center
            draw.ellipse([(cx-7, cy-7), (cx+7, cy+7)], fill=(0, 0, 255))

        # Add text annotation for grid angle
        try:
            font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 40)
        except:
            font = ImageFont.load_default()

        text = f"Grid rotation: {angle_deg:.2f}°"
        draw.text((20, 20), text, fill=(255, 255, 0), font=font)

        # Save visualization
        viz_img.save(output_path, 'JPEG', quality=95)

    except Exception as e:
        print(f"  Warning: Failed to save visualization: {e}")


def parse_arguments():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description='Extract individual Carcassonne tiles from YOLO OBB detections'
    )

    parser.add_argument(
        '--input',
        type=Path,
        required=True,
        help='Path to YOLO dataset directory (contains images/ and labels/)'
    )

    parser.add_argument(
        '--output',
        type=Path,
        required=True,
        help='Output directory for extracted tiles'
    )

    parser.add_argument(
        '--tile-size',
        type=int,
        default=256,
        help='Output tile size in pixels (default: 256)'
    )

    parser.add_argument(
        '--visualize',
        action='store_true',
        help='Save debug visualizations showing grid detection'
    )

    parser.add_argument(
        '--format',
        choices=['jpg', 'png'],
        default='jpg',
        help='Output image format (default: jpg)'
    )

    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_arguments()

    input_dir = args.input
    output_dir = args.output
    images_dir = input_dir / 'images'
    labels_dir = input_dir / 'labels'

    # Validate input directories
    if not images_dir.exists():
        print(f"Error: {images_dir} not found")
        return

    if not labels_dir.exists():
        print(f"Error: {labels_dir} not found")
        return

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.visualize:
        viz_dir = output_dir / 'visualizations'
        viz_dir.mkdir(parents=True, exist_ok=True)

    print("YOLOv8 OBB Tile Extraction")
    print(f"{'='*50}")
    print(f"Input: {input_dir}")
    print(f"Output: {output_dir}")
    print(f"Tile size: {args.tile_size}px")
    print(f"Format: {args.format}")
    print(f"{'='*50}\n")

    # Load all labels
    print("Loading YOLO OBB labels...")
    labels_dict = load_yolo_obb_labels(labels_dir)
    print(f"Loaded labels for {len(labels_dict)} images\n")

    # Track statistics
    total_images = 0
    total_tiles = 0
    failed_extractions = 0
    all_metadata = []

    # Process each image
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']
    image_files = []
    for ext in image_extensions:
        image_files.extend(images_dir.glob(ext))

    for img_file in sorted(image_files):
        # Check if we have labels for this image
        if img_file.stem not in labels_dict:
            continue

        print(f"Processing {img_file.name}...")
        total_images += 1

        try:
            # Load image
            img = Image.open(img_file).convert('RGB')
            obbs = labels_dict[img_file.stem]

            # Compute tile centers for grid rotation detection
            centers = compute_tile_centers(obbs)

            # Find grid angle
            angle_rad = find_grid_angle(centers)
            angle_deg = np.degrees(angle_rad)

            print(f"  Grid rotation: {angle_deg:.2f}°")

            # Rotate image to align grid
            if abs(angle_deg) > 0.1:  # Only rotate if angle is significant
                rotated_img = img.rotate(angle_deg, expand=True, fillcolor=(255, 255, 255))
                # Update OBB coordinates for rotation
                rotated_obbs = rotate_obb_coordinates(obbs, angle_rad, img.size, rotated_img.size)
            else:
                rotated_img = img
                rotated_obbs = obbs

            # Extract each tile
            tiles_extracted = 0
            for tile_num, (class_id, coords) in enumerate(rotated_obbs, 1):
                # Extract tile
                tile_img = extract_tile_from_obb(rotated_img, coords, args.tile_size)

                if tile_img is None:
                    failed_extractions += 1
                    continue

                # Generate filename
                tile_filename = generate_tile_filename(img_file.stem, tile_num, args.format)
                output_path = output_dir / tile_filename

                # Save tile
                if args.format == 'jpg':
                    tile_img.save(output_path, 'JPEG', quality=95)
                else:
                    tile_img.save(output_path, 'PNG')

                tiles_extracted += 1
                total_tiles += 1

                # Record metadata
                metadata = {
                    'tile_filename': tile_filename,
                    'source_image': img_file.name,
                    'tile_number': tile_num,
                    'class_id': class_id,
                    'obb_coords_normalized': coords.tolist(),
                    'grid_rotation_degrees': float(angle_deg)
                }
                all_metadata.append(metadata)

            print(f"  Extracted {tiles_extracted} tiles")

            # Save visualization if requested
            if args.visualize:
                viz_path = viz_dir / f"{img_file.stem}_grid.jpg"
                save_visualization(rotated_img, rotated_obbs, angle_deg, viz_path)

        except Exception as e:
            print(f"  Error processing {img_file.name}: {e}")
            failed_extractions += len(labels_dict[img_file.stem])

    # Save metadata
    metadata_output = {
        'extraction_info': {
            'timestamp': datetime.now().isoformat(),
            'input_dir': str(input_dir),
            'output_dir': str(output_dir),
            'total_images': total_images,
            'total_tiles': total_tiles,
            'failed_extractions': failed_extractions,
            'parameters': {
                'tile_size': args.tile_size,
                'format': args.format
            }
        },
        'tiles': all_metadata
    }

    metadata_file = output_dir / 'extraction_metadata.json'
    with open(metadata_file, 'w') as f:
        json.dump(metadata_output, f, indent=2)

    # Print summary
    print(f"\n{'='*50}")
    print(f"Extraction complete!")
    print(f"Images processed: {total_images}")
    print(f"Tiles extracted: {total_tiles}")
    print(f"Failed extractions: {failed_extractions}")
    print(f"Output directory: {output_dir}")
    print(f"Metadata saved: {metadata_file}")
    print(f"{'='*50}")


if __name__ == '__main__':
    main()
