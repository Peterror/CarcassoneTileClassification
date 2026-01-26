"""
Evaluate model: confusion matrices and misclassified tiles.
"""

import json
import numpy as np
from pathlib import Path
from collections import defaultdict
from sklearn.metrics import confusion_matrix
from tensorflow import keras
from PIL import Image

from enums import EdgeType

def load_and_predict(model_path, image_dir, labels):
    """Load model and get predictions for all samples."""
    model = keras.models.load_model(model_path)

    predictions = []
    for label in labels:
        img_path = image_dir / f"{Path(label['filename']).stem}.png"
        img = Image.open(img_path).convert('RGB')
        img_array = np.array(img, dtype=np.float32) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        preds = model.predict(img_array, verbose=0)

        # Handle different output formats (list vs dict)
        if isinstance(preds, dict):
            north_pred = preds['north_edge'][0]
            east_pred = preds['east_edge'][0]
            south_pred = preds['south_edge'][0]
            west_pred = preds['west_edge'][0]
            shield_pred = preds['has_shield'][0]
            monastery_pred = preds['has_monastery'][0]
            separated_pred = preds['has_separated_cities'][0]
        else:
            north_pred = preds[0][0]
            east_pred = preds[1][0]
            south_pred = preds[2][0]
            west_pred = preds[3][0]
            shield_pred = preds[4][0]
            monastery_pred = preds[5][0]
            separated_pred = preds[6][0]

        predictions.append({
            'filename': label['filename'],
            'true': label,
            'pred': {
                'north': int(np.argmax(north_pred)),
                'east': int(np.argmax(east_pred)),
                'south': int(np.argmax(south_pred)),
                'west': int(np.argmax(west_pred)),
                'has_shield': float(np.squeeze(shield_pred)) > 0.5,
                'has_monastery': float(np.squeeze(monastery_pred)) > 0.5,
                'has_separated_cities': float(np.squeeze(separated_pred)) > 0.5,
            },
            'confidence': {
                'north': float(np.max(north_pred)),
                'east': float(np.max(east_pred)),
                'south': float(np.max(south_pred)),
                'west': float(np.max(west_pred)),
            }
        })

    return predictions


def print_confusion_matrices(predictions):
    """Print confusion matrix for each edge direction."""
    edge_names = [e.name for e in EdgeType]

    for direction in ['north', 'east', 'south', 'west']:
        y_true = [p['true']['edges'][direction] for p in predictions]
        y_pred = [p['pred'][direction] for p in predictions]

        cm = confusion_matrix(y_true, y_pred, labels=list(range(len(EdgeType))))

        # Calculate per-class accuracy
        accuracies = []
        for i in range(len(EdgeType)):
            total = sum(cm[i])
            correct = cm[i][i] if total > 0 else 0
            acc = correct / total if total > 0 else 0
            accuracies.append((edge_names[i], correct, total, acc))

        print(f"\n{'='*50}")
        print(f"{direction.upper()} EDGE CONFUSION MATRIX")
        print(f"{'='*50}")

        # Header
        print(f"{'True/Pred':<10}", end="")
        for name in edge_names:
            print(f"{name[:5]:>7}", end="")
        print(f"{'Acc':>8}")

        # Rows
        for i, name in enumerate(edge_names):
            print(f"{name:<10}", end="")
            for j in range(len(edge_names)):
                val = cm[i][j]
                if val > 0:
                    print(f"{val:>7}", end="")
                else:
                    print(f"{'·':>7}", end="")
            # Accuracy for this class
            total = sum(cm[i])
            acc = cm[i][i] / total if total > 0 else 0
            print(f"{acc:>7.0%}")

        # Overall accuracy for this direction
        total_correct = sum(cm[i][i] for i in range(len(EdgeType)))
        total_samples = sum(sum(row) for row in cm)
        print(f"\nOverall {direction} accuracy: {total_correct}/{total_samples} = {total_correct/total_samples:.1%}")


def print_misclassified_tiles(predictions):
    """Print tiles with misclassified edges."""
    print(f"\n{'='*50}")
    print("MISCLASSIFIED TILES")
    print(f"{'='*50}")

    edge_names = ['FIELD', 'ROAD', 'CITY', 'RIVER']

    # Group errors by type
    errors_by_direction = defaultdict(list)

    for p in predictions:
        for direction in ['north', 'east', 'south', 'west']:
            true_edge = p['true']['edges'][direction]
            pred_edge = p['pred'][direction]

            if true_edge != pred_edge:
                errors_by_direction[direction].append({
                    'filename': p['filename'],
                    'true': edge_names[true_edge],
                    'pred': edge_names[pred_edge],
                    'confidence': p['confidence'][direction]
                })

    for direction in ['north', 'east', 'south', 'west']:
        errors = errors_by_direction[direction]
        print(f"\n{direction.upper()} errors ({len(errors)} total):")

        # Sort by confidence (high confidence errors are more concerning)
        errors.sort(key=lambda x: -x['confidence'])

        for err in errors[:10]:  # Show top 10
            print(f"  {err['filename']:<25} {err['true']:>5} -> {err['pred']:<5} (conf: {err['confidence']:.0%})")

        if len(errors) > 10:
            print(f"  ... and {len(errors) - 10} more")


def print_worst_tiles(predictions):
    """Print tiles with multiple edge errors."""
    print(f"\n{'='*50}")
    print("TILES WITH MULTIPLE ERRORS")
    print(f"{'='*50}")

    edge_names = ['FIELD', 'ROAD', 'CITY', 'RIVER']

    tile_errors = []
    for p in predictions:
        errors = []
        for direction in ['north', 'east', 'south', 'west']:
            true_edge = p['true']['edges'][direction]
            pred_edge = p['pred'][direction]
            if true_edge != pred_edge:
                errors.append(f"{direction[0].upper()}:{edge_names[true_edge][:1]}->{edge_names[pred_edge][:1]}")

        if len(errors) >= 2:
            tile_errors.append((p['filename'], errors))

    tile_errors.sort(key=lambda x: -len(x[1]))

    print(f"\nFound {len(tile_errors)} tiles with 2+ edge errors:\n")
    for filename, errors in tile_errors[:20]:
        print(f"  {filename:<25} {', '.join(errors)}")


def main():
    model_path = Path('models/best_model.keras')
    image_dir = Path('processed/images')
    labels_file = Path('processed/labels.json')

    if not model_path.exists():
        model_path = Path('models/final_model.keras')

    if not model_path.exists():
        print("Error: No trained model found in models/")
        return

    print(f"Loading model from {model_path}")

    with open(labels_file) as f:
        labels = json.load(f)

    print(f"Evaluating on {len(labels)} images...")
    predictions = load_and_predict(model_path, image_dir, labels)

    print_confusion_matrices(predictions)
    print_misclassified_tiles(predictions)
    print_worst_tiles(predictions)


if __name__ == '__main__':
    main()
