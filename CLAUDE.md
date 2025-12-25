# Project Context for Claude

## Project Summary

**Carcassonne Tile Classification** - MobileNetV2-based multi-output classifier for identifying Carcassonne game tiles. Trains on 336 photos (84 tile types) and exports to CoreML for iOS deployment.

## Key Facts

- **Purpose**: Part of Carcassonne AR pipeline (AR → Detection → **Classification** → Game Logic)
- **Training**: Windows PC, RTX 3080, TensorFlow/Keras
- **Deployment**: iOS via CoreML (.mlpackage)
- **Model**: MobileNetV2 base + 7 output heads (4 edges + 3 features)
- **Dataset**: 336 photos, filename-based labels (`{N}{E}{S}{W}[mods]_#.ext`)

## Architecture

**Outputs (7 total):**
1. `north_edge`, `east_edge`, `south_edge`, `west_edge` - softmax (4 classes: field/road/city/river)
2. `has_shield`, `has_monastery`, `has_separated_cities` - sigmoid (binary)

**Training:** Two-phase (frozen base 30 epochs → fine-tune top 30 layers 20 epochs)

## File Structure

```
scripts/           # All Python code (enums, parse, preprocess, generator, model, train, convert)
raw_photos/        # Original 336 tile photos
processed/         # Preprocessed 128×128 images + labels.json
models/            # Keras checkpoints (.keras)
output/            # Final CoreML model (.mlpackage)
```

## Workflow

```bash
1. python scripts/parse_labels.py      # Filename → labels.json
2. python scripts/preprocess.py        # Crop + resize to 128×128
3. python scripts/train.py             # Two-phase training (~15 min)
4. python scripts/convert_coreml.py    # Export to iOS
```

## Naming Convention

**Filenames:** `{N}{E}{S}{W}[modifiers][_duplicateNum].ext`
- Edges: `c`=city, `r`=road, `w`=river, `g`=field
- Modifiers: `s`=shield, `m`=monastery, `X`=separated
- Example: `wcwcXm_1.jpeg` = River-City-River-City, separated+monastery, duplicate #1

## Enum Alignment

**Critical:** Python `EdgeType` enum must match iOS Swift enum:
```python
FIELD = 0, ROAD = 1, CITY = 2, RIVER = 3
```

## Common Tasks

- **Add new tile type**: Add photos to `raw_photos/`, rerun workflow
- **Improve accuracy**: Adjust augmentation in `generator.py`, tune hyperparameters in `train.py`
- **Debug preprocessing**: Check `processed/images/` for crop quality
- **Monitor training**: `tensorboard --logdir logs`

## Target Metrics

Edges >95%, Shield >95%, Monastery >98%, Separated >90%

## Notes

- No "Phase" terminology in docs (removed for clarity)
- Class imbalance handled via automatic weighting in training
- River edges typically have fewer samples
- Separated cities is hardest to classify (subtle visual difference)
