"""
Convert trained Keras model to CoreML for iOS deployment.
"""

import coremltools as ct
from tensorflow import keras
from pathlib import Path


def convert_to_coreml(
    keras_model_path: Path,
    output_path: Path,
    quantize: bool = True
) -> None:
    """
    Convert Keras model to CoreML with proper configuration.

    Args:
        keras_model_path: Path to .keras model
        output_path: Path for .mlpackage output
        quantize: Whether to use FP16 quantization
    """

    print(f"Loading Keras model from {keras_model_path}")
    model = keras.models.load_model(keras_model_path)

    # Define input as image type
    image_input = ct.ImageType(
        name="tile_image",
        shape=(1, 128, 128, 3),
        scale=1/255.0,  # Normalize 0-255 to 0-1
        color_layout=ct.colorlayout.RGB
    )

    # Conversion settings
    print("Converting to CoreML...")
    mlmodel = ct.convert(
        model,
        inputs=[image_input],
        minimum_deployment_target=ct.target.iOS17,
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16 if quantize else ct.precision.FLOAT32
    )

    # Add metadata
    mlmodel.author = "CarcassoneAR"
    mlmodel.short_description = "Classifies Carcassonne tile edges and features"
    mlmodel.version = "1.0"

    # Add output descriptions
    spec = mlmodel.get_spec()

    # Note: Output names may vary. Check with:
    # print([o.name for o in spec.description.output])

    # Save model
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mlmodel.save(str(output_path))

    # Report size
    if output_path.exists():
        # For mlpackage, calculate total size
        total_size = sum(
            f.stat().st_size
            for f in output_path.rglob('*')
            if f.is_file()
        )
        print(f"\nCoreML model saved to {output_path}")
        print(f"Model size: {total_size / 1024 / 1024:.2f} MB")
    else:
        print(f"\nCoreML model saved to {output_path}")


def main():
    keras_path = Path('models/final_model.keras')
    coreml_path = Path('output/CarcassonneTileClassifier.mlpackage')

    if not keras_path.exists():
        print(f"Error: Keras model not found at {keras_path}")
        print("Run train.py first.")
        return

    convert_to_coreml(
        keras_path,
        coreml_path,
        quantize=True  # FP16 for smaller size
    )

    print("\nNext steps:")
    print("1. Copy .mlpackage to your Xcode project")
    print("2. Xcode will auto-generate Swift interface")
    print("3. Use CarcassonneTileClassifier class in code")


if __name__ == '__main__':
    main()
