"""Инференс лучшей модели на сырой тестовой выборке.

Пример запуска:
    python inference.py --test_path data/interim/test.csv
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

MODEL_PATH = Path(__file__).resolve().parent / "models" / "final_model.joblib"
TARGET = "rent_rub"


def predict(model, data: pd.DataFrame) -> np.ndarray:
    """Прогноз в рублях по сырому DataFrame."""
    return model.predict(data)


def parse_target(values: pd.Series) -> pd.Series:
    """Строки вида '13 500' -> числа."""
    return pd.to_numeric(
        values.astype("string").str.replace(r"\s+", "", regex=True),
        errors="coerce",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict rent with the saved pipeline.")
    parser.add_argument("--test_path", required=True, type=Path, help="Путь к сырому test CSV")
    args = parser.parse_args()

    test_path: Path = args.test_path
    test = pd.read_csv(test_path, sep=";", dtype=str, keep_default_na=False, encoding="utf-8")
    if TARGET not in test.columns:
        raise ValueError(f"В тестовой выборке нет колонки {TARGET!r}")

    model = joblib.load(MODEL_PATH)
    features = test.drop(columns=[TARGET])
    y_true = parse_target(test[TARGET])
    if y_true.isna().any():
        raise ValueError("В rent_rub есть нечисловые/пустые значения — метрики посчитать нельзя")

    pred = predict(model, features)
    if len(pred) != len(test) or not np.isfinite(pred).all():
        raise ValueError("Модель вернула некорректные прогнозы")

    r2 = r2_score(y_true, pred)
    mae = mean_absolute_error(y_true, pred)
    rmse = np.sqrt(mean_squared_error(y_true, pred))

    out_dir = test_path.parent
    stem = test_path.stem
    test.assign(predict=pred).to_csv(
        out_dir / f"{stem}_predicts.csv", sep=";", index=False, encoding="utf-8"
    )
    (out_dir / f"{stem}_metrics.txt").write_text(
        f"R2={r2:.6f}|MAE={mae:.6f}|RMSE={rmse:.6f}", encoding="utf-8"
    )

    print(f"n={len(test)} | R2={r2:.6f} | MAE={mae:.2f} | RMSE={rmse:.2f}")
    print(f"predictions: {out_dir / f'{stem}_predicts.csv'}")
    print(f"metrics:     {out_dir / f'{stem}_metrics.txt'}")


if __name__ == "__main__":
    main()
