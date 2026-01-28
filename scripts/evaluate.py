"""
Evaluate model: confusion matrices and misclassified tiles.
"""

import json
import numpy as np
import random
from pathlib import Path
from collections import defaultdict
from sklearn.metrics import confusion_matrix, precision_recall_curve, auc
from sklearn.model_selection import train_test_split
from tensorflow import keras
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

from enums import EdgeType
from generator import TileDataGenerator
from train import SEED

# Set reproducibility
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# Target metrics thresholds
TARGET_EDGE_ACCURACY = 0.95
TARGET_SHIELD_ACCURACY = 0.95
TARGET_MONASTERY_ACCURACY = 0.98
TARGET_SEPARATED_ACCURACY = 0.95

# Visualization parameters
AUGMENTED_SAMPLES_COUNT = 400
AUGMENTED_GRID_SIZE = (20, 20)

def load_and_predict(model_path, image_dir, labels):
    """Load model and get predictions for all samples."""
    model = keras.models.load_model(model_path)

    predictions = []
    for label in labels:
        # Handle namespaced filenames (e.g., "expansion/tile.jpg" -> "expansion/tile.png")
        filename = label['filename']
        if '/' in filename:
            namespace, base_filename = filename.split('/', 1)
            img_path = image_dir / namespace / f"{Path(base_filename).stem}.png"
        else:
            img_path = image_dir / f"{Path(filename).stem}.png"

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
            'pred_raw': {
                'north': north_pred,
                'east': east_pred,
                'south': south_pred,
                'west': west_pred,
                'has_shield': float(np.squeeze(shield_pred)),
                'has_monastery': float(np.squeeze(monastery_pred)),
                'has_separated_cities': float(np.squeeze(separated_pred)),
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
    edge_abbrev = ['G', 'R', 'C', 'W']  # G=field, R=road, C=city, W=river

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
                    'true_abbrev': edge_abbrev[true_edge],
                    'pred_abbrev': edge_abbrev[pred_edge],
                    'confidence': p['confidence'][direction]
                })

    for direction in ['north', 'east', 'south', 'west']:
        errors = errors_by_direction[direction]
        print(f"\n{direction.upper()} errors ({len(errors)} total):")

        # Sort by confidence (high confidence errors are more concerning)
        errors.sort(key=lambda x: -x['confidence'])

        for err in errors[:10]:  # Show top 10
            print(f"  {err['filename']:<25} {err['true_abbrev']}->{err['pred_abbrev']} ({err['true']} -> {err['pred']}, conf: {err['confidence']:.0%})")

        if len(errors) > 10:
            print(f"  ... and {len(errors) - 10} more")


def print_worst_tiles(predictions):
    """Print tiles with multiple edge errors."""
    print(f"\n{'='*50}")
    print("TILES WITH MULTIPLE ERRORS")
    print(f"{'='*50}")

    edge_abbrev = ['G', 'R', 'C', 'W']  # G=field, R=road, C=city, W=river

    tile_errors = []
    for p in predictions:
        errors = []
        for direction in ['north', 'east', 'south', 'west']:
            true_edge = p['true']['edges'][direction]
            pred_edge = p['pred'][direction]
            if true_edge != pred_edge:
                errors.append(f"{direction[0].upper()}:{edge_abbrev[true_edge]}->{edge_abbrev[pred_edge]}")

        if len(errors) >= 2:
            tile_errors.append((p['filename'], errors))

    tile_errors.sort(key=lambda x: -len(x[1]))

    print(f"\nFound {len(tile_errors)} tiles with 2+ edge errors:\n")
    for filename, errors in tile_errors[:20]:
        print(f"  {filename:<25} {', '.join(errors)}")


def print_binary_feature_metrics(predictions):
    """Print metrics for binary features (shield, monastery, separated cities)."""
    features = [
        ('has_shield', 'SHIELD'),
        ('has_monastery', 'MONASTERY'),
        ('has_separated_cities', 'SEPARATED CITIES')
    ]

    for feature_key, feature_name in features:
        print(f"\n{'='*50}")
        print(f"{feature_name} METRICS")
        print(f"{'='*50}")

        # Get true and predicted values
        y_true = [p['true'][feature_key] for p in predictions]
        y_pred = [p['pred'][feature_key] for p in predictions]

        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred, labels=[False, True])

        # Calculate metrics
        tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
        total = tn + fp + fn + tp
        accuracy = (tp + tn) / total if total > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        # Print confusion matrix
        print(f"\nConfusion Matrix:")
        print(f"{'True/Pred':<12} {'Negative':>10} {'Positive':>10} {'Recall':>10}")
        print(f"{'Negative':<12} {tn:>10} {fp:>10} {specificity:>9.1%}")
        print(f"{'Positive':<12} {fn:>10} {tp:>10} {recall:>9.1%}")
        print(f"{'Precision':<12} {(tn/(tn+fn) if (tn+fn)>0 else 0):>9.1%} {precision:>9.1%}")

        # Print summary metrics
        print(f"\nMetrics:")
        print(f"  Accuracy:    {accuracy:.1%} ({tp + tn}/{total})")
        print(f"  Precision:   {precision:.1%}")
        print(f"  Recall:      {recall:.1%}")
        print(f"  Specificity: {specificity:.1%}")
        print(f"  F1 Score:    {f1:.1%}")

        # Print distribution
        true_positives = sum(y_true)
        true_negatives = len(y_true) - true_positives
        print(f"\nDistribution:")
        print(f"  Total samples: {total}")
        print(f"  Positive (True): {true_positives} ({true_positives/total:.1%})")
        print(f"  Negative (False): {true_negatives} ({true_negatives/total:.1%})")

        # Print errors
        print(f"\nErrors:")
        print(f"  False Positives: {fp} (predicted {feature_name.lower()} but none present)")
        print(f"  False Negatives: {fn} (missed {feature_name.lower()})")

        # Show misclassified examples
        if fp > 0 or fn > 0:
            print(f"\nMisclassified tiles:")
            fp_tiles = [p['filename'] for p in predictions
                       if not p['true'][feature_key] and p['pred'][feature_key]]
            fn_tiles = [p['filename'] for p in predictions
                       if p['true'][feature_key] and not p['pred'][feature_key]]

            if fp_tiles:
                print(f"  False Positives ({len(fp_tiles)}):")
                for tile in fp_tiles[:10]:
                    print(f"    {tile}")
                if len(fp_tiles) > 10:
                    print(f"    ... and {len(fp_tiles) - 10} more")

            if fn_tiles:
                print(f"  False Negatives ({len(fn_tiles)}):")
                for tile in fn_tiles[:10]:
                    print(f"    {tile}")
                if len(fn_tiles) > 10:
                    print(f"    ... and {len(fn_tiles) - 10} more")


def create_visualizations(predictions, output_dir):
    """Generate all evaluation plots."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nGenerating visualizations in {output_dir}/...")

    # Set style
    sns.set_style("whitegrid")
    plt.rcParams['figure.dpi'] = 150

    # 1. Confusion matrix heatmaps for edges
    plot_edge_confusion_matrices(predictions, output_dir)

    # 2. Binary feature confusion matrices
    plot_binary_confusion_matrices(predictions, output_dir)

    # 3. PR curves for binary features
    plot_pr_curves(predictions, output_dir)

    # 4. Confidence distributions
    plot_confidence_distributions(predictions, output_dir)

    # 5. Overall metrics summary
    plot_metrics_summary(predictions, output_dir)

    # 6. Per-class edge accuracy
    plot_edge_class_accuracy(predictions, output_dir)

    print(f"Visualizations saved to {output_dir}/")


def plot_edge_confusion_matrices(predictions, output_dir):
    """Plot confusion matrix heatmaps for each edge direction."""
    edge_names = ['Field', 'Road', 'City', 'River']

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    for idx, direction in enumerate(['north', 'east', 'south', 'west']):
        y_true = [p['true']['edges'][direction] for p in predictions]
        y_pred = [p['pred'][direction] for p in predictions]

        cm = confusion_matrix(y_true, y_pred, labels=list(range(len(EdgeType))))

        # Normalize by row (true labels), handle division by zero
        row_sums = cm.sum(axis=1)[:, np.newaxis]
        cm_norm = np.divide(cm.astype('float'), row_sums,
                           out=np.zeros_like(cm, dtype=float),
                           where=row_sums!=0)

        # Plot
        sns.heatmap(cm_norm, annot=cm, fmt='d', cmap='Blues',
                   xticklabels=edge_names, yticklabels=edge_names,
                   ax=axes[idx], cbar_kws={'label': 'Normalized'})

        # Calculate accuracy
        accuracy = np.trace(cm) / np.sum(cm)
        axes[idx].set_title(f'{direction.capitalize()} Edge (Acc: {accuracy:.1%})',
                          fontsize=12, fontweight='bold')
        axes[idx].set_xlabel('Predicted')
        axes[idx].set_ylabel('True')

    plt.tight_layout()
    plt.savefig(output_dir / 'confusion_matrices_edges.png', bbox_inches='tight')
    plt.close()


def plot_binary_confusion_matrices(predictions, output_dir):
    """Plot confusion matrices for binary features."""
    features = [
        ('has_shield', 'Shield'),
        ('has_monastery', 'Monastery'),
        ('has_separated_cities', 'Separated Cities')
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for idx, (feature_key, feature_name) in enumerate(features):
        y_true = [p['true'][feature_key] for p in predictions]
        y_pred = [p['pred'][feature_key] for p in predictions]

        cm = confusion_matrix(y_true, y_pred, labels=[False, True])

        # Normalize, handle division by zero
        row_sums = cm.sum(axis=1)[:, np.newaxis]
        cm_norm = np.divide(cm.astype('float'), row_sums,
                           out=np.zeros_like(cm, dtype=float),
                           where=row_sums!=0)

        # Plot
        sns.heatmap(cm_norm, annot=cm, fmt='d', cmap='Greens',
                   xticklabels=['Absent', 'Present'],
                   yticklabels=['Absent', 'Present'],
                   ax=axes[idx], cbar_kws={'label': 'Normalized'})

        accuracy = (cm[0][0] + cm[1][1]) / np.sum(cm)
        axes[idx].set_title(f'{feature_name}\n(Acc: {accuracy:.1%})',
                           fontsize=12, fontweight='bold')
        axes[idx].set_xlabel('Predicted')
        axes[idx].set_ylabel('True')

    plt.tight_layout()
    plt.savefig(output_dir / 'confusion_matrices_features.png', bbox_inches='tight')
    plt.close()


def plot_pr_curves(predictions, output_dir):
    """Plot precision-recall curves for binary features."""
    features = [
        ('has_shield', 'Shield'),
        ('has_monastery', 'Monastery'),
        ('has_separated_cities', 'Separated Cities')
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for idx, (feature_key, feature_name) in enumerate(features):
        y_true = np.array([p['true'][feature_key] for p in predictions])
        y_scores = np.array([p['pred_raw'][feature_key] for p in predictions])

        # Calculate PR curve
        precision, recall, thresholds = precision_recall_curve(y_true, y_scores)
        pr_auc = auc(recall, precision)

        # Plot
        axes[idx].plot(recall, precision, linewidth=2, label=f'AP = {pr_auc:.3f}')
        axes[idx].fill_between(recall, precision, alpha=0.2)
        axes[idx].set_xlabel('Recall', fontsize=11)
        axes[idx].set_ylabel('Precision', fontsize=11)
        axes[idx].set_title(f'{feature_name} PR Curve', fontsize=12, fontweight='bold')
        axes[idx].set_xlim([0, 1])
        axes[idx].set_ylim([0, 1.05])
        axes[idx].grid(True, alpha=0.3)
        axes[idx].legend(loc='lower left')

        # Add F1 contours
        f_scores = np.linspace(0.2, 0.9, num=8)
        for f_score in f_scores:
            x = np.linspace(0.01, 1)
            y = f_score * x / (2 * x - f_score)
            axes[idx].plot(x[y >= 0], y[y >= 0], 'gray', alpha=0.2, linestyle='--', linewidth=0.5)

    plt.tight_layout()
    plt.savefig(output_dir / 'pr_curves.png', bbox_inches='tight')
    plt.close()


def plot_confidence_distributions(predictions, output_dir):
    """Plot confidence score distributions for edge predictions."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    for idx, direction in enumerate(['north', 'east', 'south', 'west']):
        correct_conf = []
        incorrect_conf = []

        for p in predictions:
            conf = p['confidence'][direction]
            true_edge = p['true']['edges'][direction]
            pred_edge = p['pred'][direction]

            if true_edge == pred_edge:
                correct_conf.append(conf)
            else:
                incorrect_conf.append(conf)

        # Plot histograms
        bins = np.linspace(0, 1, 30)
        axes[idx].hist(correct_conf, bins=bins, alpha=0.7, label='Correct', color='green', edgecolor='black')
        axes[idx].hist(incorrect_conf, bins=bins, alpha=0.7, label='Incorrect', color='red', edgecolor='black')

        axes[idx].set_xlabel('Confidence Score', fontsize=11)
        axes[idx].set_ylabel('Count', fontsize=11)
        axes[idx].set_title(f'{direction.capitalize()} Edge Confidence Distribution',
                          fontsize=12, fontweight='bold')
        axes[idx].grid(True, alpha=0.3, axis='y')

        # Add mean lines
        if correct_conf:
            axes[idx].axvline(np.mean(correct_conf), color='green', linestyle='--',
                            linewidth=2, alpha=0.7, label=f'Correct μ={np.mean(correct_conf):.2f}')
        if incorrect_conf:
            axes[idx].axvline(np.mean(incorrect_conf), color='red', linestyle='--',
                            linewidth=2, alpha=0.7, label=f'Incorrect μ={np.mean(incorrect_conf):.2f}')

        # Add legend after all elements are created
        axes[idx].legend(loc='upper left')

    plt.tight_layout()
    plt.savefig(output_dir / 'confidence_distributions.png', bbox_inches='tight')
    plt.close()


def plot_metrics_summary(predictions, output_dir):
    """Plot overall metrics summary bar chart."""
    # Calculate edge accuracies
    edge_accuracies = {}
    for direction in ['north', 'east', 'south', 'west']:
        y_true = [p['true']['edges'][direction] for p in predictions]
        y_pred = [p['pred'][direction] for p in predictions]
        cm = confusion_matrix(y_true, y_pred)
        accuracy = np.trace(cm) / np.sum(cm)
        edge_accuracies[direction.capitalize()] = accuracy

    # Calculate feature metrics
    feature_metrics = {}
    features = [
        ('has_shield', 'Shield'),
        ('has_monastery', 'Monastery'),
        ('has_separated_cities', 'Separated')
    ]

    for feature_key, feature_name in features:
        y_true = [p['true'][feature_key] for p in predictions]
        y_pred = [p['pred'][feature_key] for p in predictions]
        cm = confusion_matrix(y_true, y_pred)
        accuracy = (cm[0][0] + cm[1][1]) / np.sum(cm) if np.sum(cm) > 0 else 0
        feature_metrics[feature_name] = accuracy

    # Create bar plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Edge accuracies
    directions = list(edge_accuracies.keys())
    accuracies = list(edge_accuracies.values())
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']

    bars1 = ax1.bar(directions, accuracies, color=colors, edgecolor='black', linewidth=1.5)
    ax1.set_ylabel('Accuracy', fontsize=12)
    ax1.set_title('Edge Classification Accuracy', fontsize=13, fontweight='bold')
    ax1.set_ylim([0, 1.05])
    ax1.grid(True, alpha=0.3, axis='y')
    ax1.axhline(y=TARGET_EDGE_ACCURACY, color='green', linestyle='--', linewidth=2, alpha=0.5,
                label=f'Target ({TARGET_EDGE_ACCURACY:.0%})')

    # Add value labels on bars
    for bar in bars1:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1%}', ha='center', va='bottom', fontweight='bold')

    ax1.legend(loc='lower right')

    # Feature accuracies
    features_list = list(feature_metrics.keys())
    accuracies_features = list(feature_metrics.values())
    colors_features = ['#9467bd', '#8c564b', '#e377c2']

    bars2 = ax2.bar(features_list, accuracies_features, color=colors_features,
                    edgecolor='black', linewidth=1.5)
    ax2.set_ylabel('Accuracy', fontsize=12)
    ax2.set_title('Feature Classification Accuracy', fontsize=13, fontweight='bold')
    ax2.set_ylim([0, 1.05])
    ax2.grid(True, alpha=0.3, axis='y')

    # Draw individual target lines for each feature
    feature_targets = [TARGET_SHIELD_ACCURACY, TARGET_MONASTERY_ACCURACY, TARGET_SEPARATED_ACCURACY]
    for i, target in enumerate(feature_targets):
        ax2.plot([i - 0.4, i + 0.4], [target, target], color='green', linestyle='--',
                linewidth=2, alpha=0.5)

    # Add legend for targets
    from matplotlib.lines import Line2D
    legend_elements = [Line2D([0], [0], color='green', linestyle='--', linewidth=2, alpha=0.5,
                             label=f'Targets: Shield {TARGET_SHIELD_ACCURACY:.0%}, Monastery {TARGET_MONASTERY_ACCURACY:.0%}, Separated {TARGET_SEPARATED_ACCURACY:.0%}')]
    ax2.legend(handles=legend_elements, fontsize=9, loc='lower right')

    # Add value labels
    for bar in bars2:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1%}', ha='center', va='bottom', fontweight='bold')

    ax2.legend()

    plt.tight_layout()
    plt.savefig(output_dir / 'metrics_summary.png', bbox_inches='tight')
    plt.close()


def plot_edge_class_accuracy(predictions, output_dir):
    """Plot per-class accuracy for each edge type."""
    edge_names = ['Field', 'Road', 'City', 'River']
    edge_abbrev = ['G', 'R', 'C', 'W']

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for idx, direction in enumerate(['north', 'east', 'south', 'west']):
        y_true = [p['true']['edges'][direction] for p in predictions]
        y_pred = [p['pred'][direction] for p in predictions]

        cm = confusion_matrix(y_true, y_pred, labels=list(range(len(EdgeType))))

        # Calculate per-class metrics
        accuracies = []
        counts = []
        for i in range(len(EdgeType)):
            total = sum(cm[i])
            if total > 0:
                acc = cm[i][i] / total
                accuracies.append(acc)
                counts.append(total)
            else:
                accuracies.append(0)
                counts.append(0)

        # Create bar plot
        x = np.arange(len(edge_names))
        bars = axes[idx].bar(x, accuracies, color=['#2ecc71', '#3498db', '#e74c3c', '#9b59b6'],
                            edgecolor='black', linewidth=1.5)

        axes[idx].set_ylabel('Accuracy', fontsize=11)
        axes[idx].set_title(f'{direction.capitalize()} Edge - Per-Class Accuracy',
                          fontsize=12, fontweight='bold')
        axes[idx].set_xticks(x)
        axes[idx].set_xticklabels([f'{name}\n({abbrev})' for name, abbrev in zip(edge_names, edge_abbrev)])
        axes[idx].set_ylim([0, 1.05])
        axes[idx].grid(True, alpha=0.3, axis='y')
        axes[idx].axhline(y=TARGET_EDGE_ACCURACY, color='green', linestyle='--', linewidth=1.5,
                         alpha=0.5, label=f'Target ({TARGET_EDGE_ACCURACY:.0%})')

        # Add value labels and sample counts
        for i, (bar, count) in enumerate(zip(bars, counts)):
            height = bar.get_height()
            axes[idx].text(bar.get_x() + bar.get_width()/2., height,
                         f'{height:.1%}\n(n={count})', ha='center', va='bottom',
                         fontsize=9, fontweight='bold')

        axes[idx].legend(loc='lower right')

    plt.tight_layout()
    plt.savefig(output_dir / 'edge_class_accuracy.png', bbox_inches='tight')
    plt.close()


def visualize_augmented_dataset(labels_file, image_dir, output_dir):
    """
    Visualize augmented training and validation datasets.
    Creates grids showing augmented samples from each dataset.
    """
    print("\nGenerating augmented dataset visualizations...")

    # Load labels
    with open(labels_file) as f:
        all_labels = json.load(f)

    # Split the same way as training (validation_split=0.2, random_state=42)
    train_labels, val_labels = train_test_split(
        all_labels,
        test_size=0.2,
        random_state=42
    )

    # Create generators with same parameters as training
    train_gen = TileDataGenerator(
        image_dir=image_dir,
        labels=train_labels,
        batch_size=32,
        augment=True,
        shuffle=True
    )

    val_gen = TileDataGenerator(
        image_dir=image_dir,
        labels=val_labels,
        batch_size=32,
        augment=False,
        shuffle=False
    )

    # Extract first N images from each generator
    print("Extracting training images...")
    train_images = extract_images_from_generator(train_gen, num_images=AUGMENTED_SAMPLES_COUNT)

    print("Extracting validation images...")
    val_images = extract_images_from_generator(val_gen, num_images=AUGMENTED_SAMPLES_COUNT)

    # Create grids
    print(f"Creating training dataset grid ({AUGMENTED_GRID_SIZE[0]}x{AUGMENTED_GRID_SIZE[1]})...")
    create_image_grid(train_images, output_dir / 'augmented_train_samples.png',
                     grid_size=AUGMENTED_GRID_SIZE, title='Training Dataset (Augmented)')

    print(f"Creating validation dataset grid ({AUGMENTED_GRID_SIZE[0]}x{AUGMENTED_GRID_SIZE[1]})...")
    create_image_grid(val_images, output_dir / 'augmented_val_samples.png',
                     grid_size=AUGMENTED_GRID_SIZE, title='Validation Dataset (Augmented)')

    print(f"Dataset visualizations saved to {output_dir}/")


def extract_images_from_generator(generator, num_images):
    """Extract a specific number of images from a data generator."""
    images = []
    batches_needed = (num_images + generator.batch_size - 1) // generator.batch_size

    for batch_idx in range(batches_needed):
        if batch_idx >= len(generator):
            break

        X_batch, _ = generator[batch_idx]

        for img in X_batch:
            if len(images) >= num_images:
                break
            images.append(img)

        if len(images) >= num_images:
            break

    return images[:num_images]


def create_image_grid(images, output_path, grid_size, title=''):
    """Create a grid visualization of images."""
    rows, cols = grid_size
    num_images = min(len(images), rows * cols)

    # Get image size from first image
    img_h, img_w = images[0].shape[:2]

    # Create figure
    fig_width = cols * 0.8
    fig_height = rows * 0.8 + 0.5  # Extra space for title
    fig = plt.figure(figsize=(fig_width, fig_height))

    if title:
        fig.suptitle(title, fontsize=16, fontweight='bold', y=0.995)

    for idx in range(num_images):
        ax = plt.subplot(rows, cols, idx + 1)
        ax.imshow(images[idx])
        ax.axis('off')

    # Fill remaining slots with white
    for idx in range(num_images, rows * cols):
        ax = plt.subplot(rows, cols, idx + 1)
        ax.imshow(np.ones((img_h, img_w, 3)))
        ax.axis('off')

    plt.subplots_adjust(wspace=0.02, hspace=0.02, left=0.01, right=0.99, top=0.98, bottom=0.01)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"  Saved {num_images} images to {output_path.name}")


def main():
    model_path = Path('models/final_model.keras')
    image_dir = Path('processed/images')
    labels_file = Path('processed/labels.json')
    output_dir = Path('evaluation')

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    if not model_path.exists():
        model_path = Path('models/best_model.keras')

    if not model_path.exists():
        print("Error: No trained model found in models/")
        return

    print(f"Loading model from {model_path}")

    with open(labels_file) as f:
        labels = json.load(f)

    print(f"Evaluating on {len(labels)} images...")
    predictions = load_and_predict(model_path, image_dir, labels)

    # Generate augmented dataset visualizations
    visualize_augmented_dataset(labels_file, image_dir, output_dir)

    # Generate performance visualizations
    create_visualizations(predictions, output_dir)

    # Then print text metrics
    print_confusion_matrices(predictions)
    print_misclassified_tiles(predictions)
    print_worst_tiles(predictions)
    print_binary_feature_metrics(predictions)


if __name__ == '__main__':
    main()
