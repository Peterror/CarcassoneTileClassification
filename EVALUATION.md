# Evaluation Guide

## Overview

The evaluation script (`scripts/evaluate.py`) provides comprehensive analysis of model performance, including visualizations similar to YOLO evaluation outputs.

## Running Evaluation

```bash
python scripts/evaluate.py
```

This will:
1. Load the best trained model from `models/best_model.keras` (or `models/final_model.keras`)
2. Generate visualizations in `evaluation/` directory
3. Print detailed metrics to console

## Generated Visualizations

All plots are saved to the `evaluation/` directory:

### 1. **confusion_matrices_edges.png**
- 2×2 grid showing confusion matrices for all edge directions (North, East, South, West)
- Heatmap visualization with actual counts and normalized values
- Overall accuracy displayed in title
- Shows which edge types are confused with each other

### 2. **confusion_matrices_features.png**
- Confusion matrices for binary features (Shield, Monastery, Separated Cities)
- Shows false positives and false negatives
- Accuracy displayed for each feature

### 3. **pr_curves.png**
- Precision-Recall curves for binary features
- Average Precision (AP) score displayed
- F1 score iso-curves shown as gray dashed lines
- Useful for understanding classification threshold trade-offs

### 4. **confidence_distributions.png**
- Histograms showing confidence score distributions for edge predictions
- Green = correct predictions, Red = incorrect predictions
- Mean confidence lines for both correct and incorrect predictions
- Helps identify if the model is calibrated (high confidence = correct)

### 5. **metrics_summary.png**
- Side-by-side bar charts showing:
  - Edge classification accuracy (North, East, South, West)
  - Feature classification accuracy (Shield, Monastery, Separated)
- Actual percentages labeled on bars

### 6. **edge_class_accuracy.png**
- Per-class accuracy for each edge type
- Shows accuracy for Field(G), Road(R), City(C), River(W)
- Sample count (n=X) displayed for each class
- Identifies which edge types are harder to classify
- Useful for detecting class imbalance issues

## Console Output

The script also prints detailed text metrics:

### Edge Confusion Matrices
- Per-direction confusion matrices with accuracy
- Shows prediction patterns for each edge

### Misclassified Tiles
- Lists tiles with incorrect edge predictions
- Sorted by confidence (high confidence errors are most concerning)
- Format: `G->C (FIELD -> CITY, conf: 95%)`

### Tiles with Multiple Errors
- Shows tiles where 2+ edges were misclassified
- Format: `N:G->C, S:W->R` (North: Field->City, South: River->Road)

### Binary Feature Metrics
For each feature (Shield, Monastery, Separated Cities):
- Confusion matrix
- Accuracy, Precision, Recall, Specificity, F1 Score
- Distribution (positive/negative samples)
- List of false positives and false negatives

## Interpreting Results

### High Confidence Errors
If incorrect predictions have high confidence scores (>0.8), the model is confidently wrong. This suggests:
- Visually similar tiles that need more training data
- Possible labeling errors in the dataset
- Need for better data augmentation

### Low Confidence Correct
If correct predictions have low confidence (<0.6), the model is uncertain. Consider:
- Adding more examples of these tile types
- Adjusting augmentation parameters
- These tiles may have ambiguous features

### Class Imbalance
Check `edge_class_accuracy.png` for sample counts. If a class has very few samples and low accuracy:
- Add more photos of that tile type to `raw_photos/`
- The automatic class weighting may need adjustment

### Feature Confusion
For binary features, check:
- **False Positives**: Model sees the feature when it's not there
- **False Negatives**: Model misses the feature when present

## Workflow Integration

After training:
```bash
# Train model
python scripts/train.py

# Evaluate and generate visualizations
python scripts/evaluate.py

# Review plots in evaluation/ folder
```

## Tips

- Run evaluation after every training session to track improvements
- Compare visualizations across training runs to see progress
- Focus on fixing high-confidence errors first
- Use misclassified tiles list to find patterns in errors
- Check edge_class_accuracy.png to identify which classes need more data
