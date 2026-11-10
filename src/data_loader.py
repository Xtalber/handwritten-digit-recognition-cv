"""Data loader for Handwritten Digit Recognition (Digits / MNIST)."""
from pathlib import Path
import pandas as pd
from sklearn.datasets import load_digits


def load_data(data_dir: Path | None = None) -> tuple[pd.DataFrame, str]:
    ds = load_digits(as_frame=True)
    df = ds.frame.copy()
    return df, "target"
