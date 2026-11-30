"""Анализ значимости признаков: коэффициенты модели и permutation importance."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance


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
