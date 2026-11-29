"""Графики распределений для разведочного анализа: гистограммы и bar-диаграммы."""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

MAX_X_TICKS = 6


def _values(series: pd.Series) -> pd.Series:
    """Приводит колонку к числам и убирает пропуски."""
    return pd.to_numeric(series, errors="coerce").dropna()


def _median_level_position(counts: pd.Series) -> float:
    """Позиция медианы на оси баров, если значения нечисловые (строковые уровни).

    Если медиана совпадает с уровнем — возвращается позиция этого бара,
    иначе интерполируется по накопленной частоте.
    """
    positions = np.arange(len(counts))
    levels = np.asarray(counts.index, dtype=object)
    median = np.median(np.repeat(positions, counts.to_numpy()))
    exact = np.where(levels == median)[0]
    if len(exact):
        return float(exact[0])
    return float(median)


def _mean_level_position(counts: pd.Series) -> float:
    """Позиция среднего на оси баров для нечисловых (строковых) уровней."""
    positions = np.arange(len(counts))
    weights = counts.to_numpy(dtype=float)
    return float(np.average(positions, weights=weights))


def _format_x_axis(ax, *, is_bar: bool, labels: list[str] | None = None) -> None:
    """Прореживает подписи оси X, чтобы они не сливались."""
    if not is_bar:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=MAX_X_TICKS))
        return
    labels = labels or []
    positions = np.arange(len(labels))
    step = max(1, math.ceil(len(labels) / MAX_X_TICKS))
    ax.set_xticks(positions[::step])
    ax.set_xticklabels(labels[::step])


def _bar_width(x: np.ndarray) -> float:
    if len(x) < 2:
        return 0.8
    steps = np.diff(np.sort(x))
    steps = steps[steps > 0]
    return 0.8 * float(steps.min()) if len(steps) else 0.8


def plot_distribution_grid(
    data: pd.DataFrame,
    columns: list[str] | None = None,
    *,
    nrows: int = 3,
    ncols: int = 5,
    discrete_max_unique: int = 15,
    bins: int = 30,
    figsize: tuple[float, float] | None = None,
    title: str | None = None,
):
    """Сетка распределений: гистограмма для непрерывных, bar для дискретных.

    Признак считается дискретным, если у него не больше `discrete_max_unique`
    уникальных значений — тогда рисуется bar по частотам каждого значения,
    бары ставятся по фактическим значениям признака, поэтому линия медианы
    попадает ровно в нужный бар. Подписи оси X прореживаются до MAX_X_TICKS.

    Параметры
    ---------
    data : DataFrame
        Данные (обычно train или train + таргет).
    columns : список колонок; по умолчанию все колонки `data`.
    nrows, ncols : размер сетки (например 3x5 = 15 панелей: 14 признаков + таргет).
    discrete_max_unique : порог «дискретности» для выбора bar вместо гистограммы.
    bins : число бинов гистограммы.
    figsize : размер фигуры; по умолчанию (ncols * 3.6, nrows * 2.8).
    title : общий заголовок фигуры.
    """
    columns = list(columns) if columns is not None else list(data.columns)
    cells = nrows * ncols
    figsize = figsize or (ncols * 3.6, nrows * 2.8)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    axes = np.atleast_1d(axes).ravel()

    if title:
        fig.suptitle(title)

    for ax, name in zip(axes, columns[:cells]):
        if name not in data.columns:
            ax.set_axis_off()
            ax.text(0.5, 0.5, f"{name}\nколонки нет в данных", ha="center", va="center")
            continue

        values = _values(data[name])
        numeric_share = values.size / max(data[name].notna().sum(), 1)

        if values.empty or numeric_share < 0.5:
            # нечисловая (категориальная) колонка: бары по уровням, медиана для номинальных не рисуется
            levels = data[name].dropna().astype(str).value_counts().sort_index()
            if levels.empty:
                ax.set_axis_off()
                ax.text(0.5, 0.5, f"{name}\nвсе значения пропущены", ha="center", va="center")
                continue
            positions = np.arange(len(levels))
            ax.bar(positions, levels.to_numpy(), color="tab:blue")
            _format_x_axis(ax, is_bar=True, labels=[str(v) for v in levels.index])
            ax.set_ylabel("частота")
            ax.set_title(f"{name}  (n={int(levels.sum())}, уникальных={len(levels)})", fontsize=9)
            ax.set_xlabel("")
            continue

        median = float(values.median())
        mean = float(values.mean())
        median_label = f"медиана {median:g}"
        mean_label = f"среднее {mean:g}"

        if values.nunique() <= discrete_max_unique:
            counts = values.value_counts().sort_index()
            numeric_levels = pd.to_numeric(pd.Series(counts.index), errors="coerce")

            if numeric_levels.notna().all():
                # бары по фактическим значениям: линия медианы попадает ровно в нужный бар
                x = numeric_levels.to_numpy(dtype=float)
                width = _bar_width(x)
                ax.bar(x, counts.to_numpy(), width=width, color="tab:blue")
                ax.axvline(median, color="green", ls="--", lw=1.5, label=median_label)
                ax.axvline(mean, color="red", ls=":", lw=1.5, label=mean_label)
                ax.set_xlim(x.min() - width, x.max() + width)
                if len(x) <= MAX_X_TICKS + 2:
                    ax.set_xticks(x)
                else:
                    _format_x_axis(ax, is_bar=False)
            else:
                # строковые уровни: бары по позициям, линия по позиции медианного уровня
                positions = np.arange(len(counts))
                ax.bar(positions, counts.to_numpy(), color="tab:blue")
                ax.axvline(
                    _median_level_position(counts),
                    color="green",
                    ls="--",
                    lw=1.5,
                    label=median_label,
                )
                ax.axvline(
                    _mean_level_position(counts),
                    color="red",
                    ls=":",
                    lw=1.5,
                    label=mean_label,
                )
                _format_x_axis(ax, is_bar=True, labels=[str(v) for v in counts.index])

            ax.set_ylabel("частота")
        else:
            ax.hist(values, bins=bins, color="tab:blue", edgecolor="white", linewidth=0.4)
            ax.axvline(median, color="green", ls="--", lw=1.5, label=median_label)
            ax.axvline(mean, color="red", ls=":", lw=1.5, label=mean_label)
            # без принудительного xlim: масштаб оси выбирает matplotlib
            ax.margins(x=0.02)
            _format_x_axis(ax, is_bar=False)
            ax.set_ylabel("частота")

        ax.set_title(f"{name}  (n={len(values)}, unique={values.nunique()})", fontsize=9)
        ax.set_xlabel("")
        ax.legend(fontsize=7, loc="upper right", frameon=False)

    for ax in axes[len(columns) :]:
        ax.set_axis_off()

    fig.tight_layout()
    return fig, axes


def numeric_skew_table(data: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Асимметрия до и после log1p — для обоснования выбора преобразования признака."""
    columns = list(columns) if columns is not None else list(data.columns)
    rows = []
    for name in columns:
        if name not in data.columns:
            continue
        values = _values(data[name])
        if values.empty:
            continue
        log_values = np.log1p(values) if (values >= 0).all() else values
        rows.append(
            {
                "признак": name,
                "n": len(values),
                "пропусков": int(pd.to_numeric(data[name], errors="coerce").isna().sum()),
                "skew": values.skew(),
                "skew_log1p": log_values.skew(),
                "медиана": values.median(),
                "среднее": values.mean(),
            }
        )
    return pd.DataFrame(rows).set_index("признак").round(3)
