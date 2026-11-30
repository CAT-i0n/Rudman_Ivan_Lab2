"""Анализ значимости признаков: коэффициенты модели и permutation importance."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score


def short_name(name: str) -> str:
    """Имя признака без префикса пайплайна (num__, cat__, num_ind__)."""
    return name.split("__", 1)[-1]


def coefficient_series(model, feature_names) -> pd.Series:
    """Коэффициенты модели.

    Для ``TransformedTargetRegressor`` берём коэффициенты внутренней модели
    (``model.regressor_``), иначе — ``model.coef_``.
    """
    estimator = getattr(model, "regressor_", model)
    if not hasattr(estimator, "coef_"):
        raise TypeError("У модели нет coef_: анализ коэффициентов не поддерживается")
    return pd.Series(estimator.coef_, index=feature_names)


def permutation_series(
    model,
    X,
    y,
    *,
    scoring: str = "neg_root_mean_squared_error",
    n_repeats: int = 10,
    random_state: int = 42,
    n_jobs: int = -1,
) -> pd.Series:
    """Средняя permutation importance по признакам.

    Для ``scoring='neg_root_mean_squared_error'`` значения интерпретируются
    как рост RMSE при перемешивании признака.
    """
    result = permutation_importance(
        model,
        X,
        y,
        scoring=scoring,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    return pd.Series(result.importances_mean, index=X.columns)


def plot_feature_importance(
    coef: pd.Series,
    perm: pd.Series,
    *,
    top: int = 15,
    figsize: tuple[float, float] = (16, 12),
    title: str = "Значимость признаков",
    coef_label: str = "коэффициент",
    perm_label: str = "ΔRMSE, ₽",
):
    """Четыре панели: топ/анти-топ по |коэффициенту| и по permutation importance."""
    coef_abs = coef.abs().sort_values(ascending=False)

    fig, axes = plt.subplots(2, 2, figsize=figsize)

    top_coef = coef.loc[coef_abs.head(top).index][::-1]
    colors = ["tab:red" if v < 0 else "tab:blue" for v in top_coef.values]
    axes[0, 0].barh([short_name(i) for i in top_coef.index], top_coef.values, color=colors)
    axes[0, 0].axvline(0, color="black", linewidth=1)
    axes[0, 0].set_title(f"Топ-{top} по |коэффициенту|")
    axes[0, 0].set_xlabel(coef_label)
    axes[0, 0].tick_params(labelsize=8)

    bottom_coef = coef.loc[coef_abs.tail(top).index][::-1]
    colors = ["tab:red" if v < 0 else "tab:blue" for v in bottom_coef.values]
    axes[0, 1].barh([short_name(i) for i in bottom_coef.index], bottom_coef.values, color=colors)
    axes[0, 1].axvline(0, color="black", linewidth=1)
    axes[0, 1].set_title(f"{top} самых слабых по |коэффициенту|")
    axes[0, 1].set_xlabel(coef_label)
    axes[0, 1].tick_params(labelsize=8)

    perm_sorted = perm.sort_values(ascending=False)
    top_perm = perm_sorted.head(top)[::-1]
    axes[1, 0].barh([short_name(i) for i in top_perm.index], top_perm.values, color="tab:green")
    axes[1, 0].set_title(f"Топ-{top} по permutation importance")
    axes[1, 0].set_xlabel(perm_label)
    axes[1, 0].tick_params(labelsize=8)

    bottom_perm = perm_sorted.tail(top)[::-1]
    axes[1, 1].barh([short_name(i) for i in bottom_perm.index], bottom_perm.values, color="tab:orange")
    axes[1, 1].axvline(0, color="black", linewidth=1)
    axes[1, 1].set_title(f"{top} самых слабых по permutation importance")
    axes[1, 1].set_xlabel(perm_label)
    axes[1, 1].tick_params(labelsize=8)

    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    return fig, axes


def residuals_frame(y_true, y_pred) -> pd.DataFrame:
    """Таблица остатков: y_true, pred, resid, abs_err, ape_%.

    ``resid = y_true - y_pred``: положительный остаток — модель занизила цену.
    """
    y_true = pd.Series(y_true)
    y_pred = pd.Series(y_pred, index=y_true.index)
    frame = pd.DataFrame({"y_true": y_true, "pred": y_pred})
    frame["resid"] = frame["y_true"] - frame["pred"]
    frame["abs_err"] = frame["resid"].abs()
    frame["ape_%"] = frame["abs_err"] / frame["y_true"] * 100
    return frame


def residual_stats(frame: pd.DataFrame) -> pd.Series:
    """Базовые параметры остатков."""
    resid = frame["resid"]
    ape = frame["ape_%"]
    return pd.Series(
        {
            "n": len(resid),
            "среднее": resid.mean(),
            "медиана": resid.median(),
            "std": resid.std(),
            "skew": resid.skew(),
            "min": resid.min(),
            "q01": resid.quantile(0.01),
            "q05": resid.quantile(0.05),
            "q25": resid.quantile(0.25),
            "q50": resid.quantile(0.50),
            "q75": resid.quantile(0.75),
            "q95": resid.quantile(0.95),
            "q99": resid.quantile(0.99),
            "max": resid.max(),
            "MAE": frame["abs_err"].mean(),
            "RMSE": float(np.sqrt(np.mean(resid.to_numpy() ** 2))),
            "R2": r2_score(frame["y_true"], frame["pred"]),
            "MdAPE_%": ape.median(),
            "доля resid > 0 (занижение), %": (resid > 0).mean() * 100,
            "доля resid < 0 (завышение), %": (resid < 0).mean() * 100,
        }
    )


def error_by_bins(frame: pd.DataFrame, bins: int = 5) -> pd.DataFrame:
    """MAE/RMSE/смещение/MdAPE по ценовым бинам."""
    data = frame.copy()
    data["bin"] = pd.qcut(data["y_true"], bins, duplicates="drop")
    table = data.groupby("bin", observed=True).agg(
        n=("y_true", "size"),
        медиана_цены=("y_true", "median"),
        MAE=("abs_err", "mean"),
        RMSE=("resid", lambda s: float(np.sqrt(np.mean(s.to_numpy() ** 2)))),
        смещение=("resid", "mean"),
        MdAPE=("ape_%", "median"),
    )
    return table


def plot_residual_distribution(resid, ax=None, bins: int = 60):
    """Гистограмма остатков с линиями нуля, среднего и медианы."""
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    resid = pd.Series(resid)
    ax.hist(resid, bins=bins, color="tab:blue", alpha=0.75)
    ax.axvline(0, color="black", linewidth=1)
    ax.axvline(resid.mean(), color="red", linestyle="--", linewidth=1, label=f"среднее {resid.mean():.0f}")
    ax.axvline(resid.median(), color="green", linestyle=":", linewidth=1, label=f"медиана {resid.median():.0f}")
    ax.set_title("Распределение остатков")
    ax.set_xlabel("факт − прогноз, ₽")
    ax.legend(fontsize=8)
    return ax


def plot_error_by_bins(frame: pd.DataFrame, ax=None, bins: int = 5):
    """Столбцы MAE/RMSE и линия смещения по ценовым бинам."""
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    table = error_by_bins(frame, bins)
    x = np.arange(len(table))
    width = 0.38

    ax.bar(x - width / 2, table["MAE"], width, label="MAE", color="tab:blue")
    ax.bar(x + width / 2, table["RMSE"], width, label="RMSE", color="tab:orange")
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{int(i.left / 1000)}–{int(i.right / 1000)}k" for i in table.index],
        fontsize=8,
    )
    ax.set_xlabel("цена, тыс. ₽")
    ax.set_ylabel("MAE / RMSE, ₽")

    ax2 = ax.twinx()
    ax2.plot(x, table["смещение"], color="tab:red", marker="o", linewidth=1.5, label="смещение")
    ax2.axhline(0, color="black", linestyle=":", linewidth=1)
    ax2.set_ylabel("смещение, ₽")

    handles1, labels1 = ax.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(handles1 + handles2, labels1 + labels2, fontsize=8, loc="upper left")
    ax.set_title(f"Ошибки по {bins} ценовым бинам")
    return ax


def plot_categorical_residuals(errors: pd.DataFrame, cat_cols, *, nrows: int = 2, ncols: int = 3, figsize=(16, 10)):
    """Boxplot остатков по категориальным признакам."""
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    for col, ax in zip(cat_cols, axes.ravel()):
        sns.boxplot(data=errors, x=col, y="resid", ax=ax, color="tab:blue")
        ax.axhline(0, color="black", linewidth=1)
        ax.set_title(f"Остатки по {col}")
        ax.set_xlabel("")
        ax.set_ylabel("факт − прогноз, ₽")
        ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    return fig, axes
