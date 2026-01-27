"""
MobileNetV2-based multi-output tile classifier.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import MobileNetV2

from enums import NUM_EDGE_CLASSES, NUM_FEATURES


def create_tile_classifier(
    input_shape: tuple = (128, 128, 3),
    freeze_base: bool = True
) -> tuple[Model, Model]:
    """
    Create MobileNetV2-based multi-output tile classifier.

    Args:
        input_shape: Input image dimensions
        freeze_base: Whether to freeze MobileNetV2 base initially

    Returns:
        (full_model, base_model) - base_model for later unfreezing
    """

    # Input layer
    inputs = keras.Input(shape=input_shape, name='tile_image')

    # MobileNetV2 base (pretrained on ImageNet)
    base_model = MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights='imagenet'
    )
    base_model.trainable = not freeze_base

    # Feature extraction
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name='global_pool')(x)
    x = layers.Dense(256, activation='relu', name='dense_shared')(x)
    x = layers.Dropout(0.3, name='dropout')(x)

    # Edge classification heads (4 classes each: field, road, city, river)
    north_edge = layers.Dense(
        NUM_EDGE_CLASSES, activation='softmax', name='north_edge'
    )(x)
    east_edge = layers.Dense(
        NUM_EDGE_CLASSES, activation='softmax', name='east_edge'
    )(x)
    south_edge = layers.Dense(
        NUM_EDGE_CLASSES, activation='softmax', name='south_edge'
    )(x)
    west_edge = layers.Dense(
        NUM_EDGE_CLASSES, activation='softmax', name='west_edge'
    )(x)

    # Binary feature heads
    has_shield = layers.Dense(
        1, activation='sigmoid', name='has_shield'
    )(x)
    has_monastery = layers.Dense(
        1, activation='sigmoid', name='has_monastery'
    )(x)
    has_separated = layers.Dense(
        1, activation='sigmoid', name='has_separated_cities'
    )(x)

    # Build model
    model = Model(
        inputs=inputs,
        outputs=[
            north_edge, east_edge, south_edge, west_edge,
            has_shield, has_monastery, has_separated
        ],
        name='TileClassifier'
    )

    return model, base_model


def compile_model(model: Model, learning_rate: float = 1e-4) -> None:
    """Compile model with multi-task losses."""

    losses = {
        'north_edge': 'categorical_crossentropy',
        'east_edge': 'categorical_crossentropy',
        'south_edge': 'categorical_crossentropy',
        'west_edge': 'categorical_crossentropy',
        'has_shield': 'binary_crossentropy',
        'has_monastery': 'binary_crossentropy',
        'has_separated_cities': 'binary_crossentropy'
    }

    # Edge losses weighted higher than feature losses
    loss_weights = {
        'north_edge': 1.0,
        'east_edge': 1.0,
        'south_edge': 1.0,
        'west_edge': 1.0,
        'has_shield': 1.0,
        'has_monastery': 0.5,
        'has_separated_cities': 0.5
    }

    metrics = {
        'north_edge': 'accuracy',
        'east_edge': 'accuracy',
        'south_edge': 'accuracy',
        'west_edge': 'accuracy',
        'has_shield': 'accuracy',
        'has_monastery': 'accuracy',
        'has_separated_cities': 'accuracy'
    }

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=losses,
        loss_weights=loss_weights,
        metrics=metrics
    )


if __name__ == '__main__':
    # Test model creation
    model, base = create_tile_classifier()
    model.summary()
    print(f"\nBase model layers: {len(base.layers)}")
    print(f"Total params: {model.count_params():,}")
