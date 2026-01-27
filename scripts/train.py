"""
Training script for tile classifier.
Two-phase training: frozen base, then fine-tuning.
"""

import json
import random
from pathlib import Path
from sklearn.model_selection import train_test_split
import numpy as np
import tensorflow as tf
from tensorflow import keras

from enums import EdgeType
from model import create_tile_classifier, compile_model
from generator import TileDataGenerator

# Reproducibility seed
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)


def calculate_class_weights(labels: list) -> dict:
    """
    Calculate class weights for edge types to handle imbalance.
    Returns weights for categorical crossentropy.
    """
    edge_counts = {e: 0 for e in range(len(EdgeType))}

    for label in labels:
        for direction in ['north', 'east', 'south', 'west']:
            edge_type = label['edges'][direction]
            edge_counts[edge_type] += 1

    total = sum(edge_counts.values())
    n_classes = len(EdgeType)

    # Inverse frequency weighting
    weights = {
        i: total / (n_classes * count) if count > 0 else 1.0
        for i, count in edge_counts.items()
    }

    print("Edge class weights:")
    for edge_type in EdgeType:
        print(f"  {edge_type.name}: {weights[edge_type.value]:.3f}")

    return weights


def main():
    # Configuration
    BATCH_SIZE = 32
    EPOCHS_PHASE1 = 80  # Frozen base (early stopping will prevent overfitting)
    EPOCHS_PHASE2 = 60  # Fine-tuning
    LEARNING_RATE_PHASE1 = 1e-4
    LEARNING_RATE_PHASE2 = 1e-5
    VALIDATION_SPLIT = 0.2

    # Paths
    labels_file = Path('processed/labels.json')
    image_dir = Path('processed/images')
    model_dir = Path('models')
    log_dir = Path('logs')

    model_dir.mkdir(exist_ok=True)
    log_dir.mkdir(exist_ok=True)

    # Load labels
    with open(labels_file) as f:
        all_labels = json.load(f)

    print(f"Total samples: {len(all_labels)}")

    # Train/validation split (stratified by edge combinations would be ideal,
    # but random split is acceptable for this dataset size)
    train_labels, val_labels = train_test_split(
        all_labels,
        test_size=VALIDATION_SPLIT,
        random_state=42
    )
    print(f"Train: {len(train_labels)}, Validation: {len(val_labels)}")

    # Calculate class weights for imbalanced edges
    class_weights = calculate_class_weights(train_labels)

    # Create data generators
    train_gen = TileDataGenerator(
        image_dir=image_dir,
        labels=train_labels,
        batch_size=BATCH_SIZE,
        augment=True,
        shuffle=True
    )

    val_gen = TileDataGenerator(
        image_dir=image_dir,
        labels=val_labels,
        batch_size=BATCH_SIZE,
        augment=True,  # Enable augmentation to test all orientations
        shuffle=False
    )

    # Create model with frozen base
    print("\nCreating model...")
    model, base_model = create_tile_classifier(freeze_base=True)
    compile_model(model, learning_rate=LEARNING_RATE_PHASE1)
    model.summary()

    # Callbacks
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            str(model_dir / 'best_model.keras'),
            monitor='val_loss',
            save_best_only=True,
            verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        ),
        keras.callbacks.TensorBoard(
            log_dir=str(log_dir),
            histogram_freq=1
        )
    ]

    # =============================================
    # Phase 1: Train with frozen MobileNetV2 base
    # =============================================
    print("\n" + "=" * 60)
    print("PHASE 1: Training with frozen MobileNetV2 base")
    print("=" * 60)

    history1 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS_PHASE1,
        callbacks=callbacks,
        verbose=1
    )

    # Save phase 1 checkpoint
    model.save(model_dir / 'phase1_model.keras')

    # =============================================
    # Phase 2: Fine-tune top layers of base model
    # =============================================
    print("\n" + "=" * 60)
    print("PHASE 2: Fine-tuning top layers of MobileNetV2")
    print("=" * 60)

    # Unfreeze last 30 layers of MobileNetV2
    base_model.trainable = True
    for layer in base_model.layers[:-30]:
        layer.trainable = False

    trainable_count = sum(1 for layer in base_model.layers if layer.trainable)
    print(f"Unfroze {trainable_count} layers for fine-tuning")

    # Recompile with lower learning rate
    compile_model(model, learning_rate=LEARNING_RATE_PHASE2)

    # Reset early stopping patience
    callbacks[1] = keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True,
        verbose=1
    )

    history2 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS_PHASE2,
        callbacks=callbacks,
        verbose=1
    )

    # =============================================
    # Final evaluation and save
    # =============================================
    print("\n" + "=" * 60)
    print("FINAL EVALUATION")
    print("=" * 60)

    metrics = model.evaluate(val_gen, verbose=1, return_dict=True)

    print(f"\nOverall loss: {metrics['loss']:.4f}")

    # Print per-head loss and accuracy pairs
    heads = [
        'north_edge', 'east_edge', 'south_edge', 'west_edge',
        'has_shield', 'has_monastery', 'has_separated_cities'
    ]
    print("\nPer-head metrics:")
    for head in heads:
        loss = metrics.get(f'{head}_loss', metrics.get(f'{head}_binary_crossentropy'))
        acc = metrics.get(f'{head}_accuracy')
        parts = []
        if loss is not None:
            parts.append(f"loss={loss:.4f}")
        if acc is not None:
            parts.append(f"accuracy={acc:.2%}")
        print(f"  {head}: {', '.join(parts)}")

    # Save final model
    model.save(model_dir / 'final_model.keras')
    print(f"\nFinal model saved to {model_dir / 'final_model.keras'}")


if __name__ == '__main__':
    main()
