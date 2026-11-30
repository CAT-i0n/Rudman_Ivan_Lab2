from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error
import pandas as pd


def measure_metrics(target, prediction) -> pd.Series:
    """
    Вычисление базовых метрик качества предсказания
    """
    return pd.Series(
        [
            r2_score(target, prediction),
            mean_absolute_error(target, prediction),
            root_mean_squared_error(target, prediction),
        ],
        index=["R2", "MAE", "RMSE"],
    )
