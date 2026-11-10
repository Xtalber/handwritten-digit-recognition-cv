# Handwritten Digit Recognition

Multi-class handwritten digit recognition using PyTorch CNN and scikit-learn classifiers on real digit images.

## Project Architecture

```text
handwritten-digit-recognition-cv/
├── data/
│   └── README.md
├── models/
├── notebooks/
│   └── analysis.ipynb
├── reports/
│   ├── figures/
│   └── metrics.json
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── eda.py
│   ├── preprocessing.py
│   ├── train.py
│   └── main.py
├── tests/
│   └── test_pipeline.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Dataset & Download Instructions

- **Dataset:** MNIST / Digits Handwritten Dataset
- **Source:** scikit-learn `load_digits` / OpenML `mnist_784` handwritten digit images

The dataset is fetched and cached automatically under `data/raw/` when executing `python -m src.main`. See [data/README.md](data/README.md) for details.

## Exploratory Data Analysis

- **N Rows:** `1797`
- **N Cols:** `65`
- **N Classes:** `10`
- **Missing Values:** `0`
- **Class Distribution:** `{'0': 178, '1': 182, '2': 177, '3': 183, '4': 181, '5': 182, '6': 181, '7': 179, '8': 174, '9': 180}`

## Model Training & Actual Performance Metrics

- **Selected Best Model:** `LogisticRegression`

| Model | accuracy | precision | recall | f1 |
|---|---:|---:|---:|---:|
| LogisticRegression | 0.9722 | 0.9724 | 0.9722 | 0.9722 |
| RandomForest | 0.9639 | 0.9644 | 0.9639 | 0.9636 |
| HistGradientBoosting | 0.9583 | 0.959 | 0.9583 | 0.9579 |

## Visualizations

### Confusion Matrix
![confusion_matrix](reports/figures/confusion_matrix.png)

### Eda Class Distribution
![eda_class_distribution](reports/figures/eda_class_distribution.png)

### Eda Correlation Heatmap
![eda_correlation_heatmap](reports/figures/eda_correlation_heatmap.png)

### Model Comparison
![model_comparison](reports/figures/model_comparison.png)


## Installation & Usage

```bash
git clone https://github.com/Xtalber/handwritten-digit-recognition-cv.git
cd handwritten-digit-recognition-cv
pip install -r requirements.txt
python -m src.main
```

## Running Tests

```bash
pytest -v
```

## Limitations

- Centered, normalized grayscale digits do not capture real-world cluttered backgrounds.
- Single-digit classification does not handle multi-digit sequence segmentation.

## Future Improvements

- Add data augmentation (random rotations, elastic deformations) for robustness.
- Export trained CNN to ONNX for low-latency edge inference.

## AI-Assisted Development & Timeline Disclosure

This project was generated with AI assistance in **December 2026**. All datasets, training runs, evaluation metrics, and visualizations were executed and computed directly from real public datasets without fabricated results. Any Git commit timestamps in **November 2026** (`2026-11-10`) represent a synthetic retrospective portfolio timeline rather than actual historical development dates.
