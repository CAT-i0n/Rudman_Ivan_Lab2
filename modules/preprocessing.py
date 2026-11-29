from sklearn.base import BaseEstimator, TransformerMixin
import pandas as pd
import numpy as np


class ParseTypes(BaseEstimator, TransformerMixin):
    """
    Сырые строки -> типизированный DataFrame. Без обучения, поэтому fit ничего не запоминает.
    """

    num_comma = [
        "total_area",
        "living_area",
        "kitchen_area",
        "ceiling_height",
        "distance_to_center_km",
        "owner_rating",
        "response_time_hours",
    ]
    num_plain = ["floors_total", "floor", "metro_distance_m"]
    int_null = ["year_built", "balcony", "max_tenants"]
    bool_cols = ["elevator", "appliances", "pets_allowed"]
    cat_cols = ["district", "house_type", "renovation", "furniture", "parking", "seller_type"]

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.drop(["listing_id"], axis=1)
        X[self.num_comma] = X[self.num_comma].apply(
            lambda s: pd.to_numeric(s.str.replace(",", ".", regex=False), errors="coerce")
        )
        X[self.num_plain] = X[self.num_plain].apply(pd.to_numeric, errors="coerce")
        X[self.int_null] = X[self.int_null].apply(pd.to_numeric, errors="coerce").astype("Int64")
        X["rooms"] = X["rooms"].replace({"студия": 0}).pipe(pd.to_numeric, errors="coerce")
        X[self.bool_cols] = X[self.bool_cols].apply(lambda s: s.map({"1": True, "0": False}))
        X["publication_date"] = pd.to_datetime(X["publication_date"], errors="coerce")
        X[self.cat_cols] = X[self.cat_cols].astype("category")
        return X


def parse_rent(rent: pd.Series) -> pd.Series:
    """
    Преобразование таргета в числовой тип
    """
    rent = rent.copy()
    return rent.str.replace(" ", "").apply(pd.to_numeric)


class RenovationCatResolver(BaseEstimator, TransformerMixin):
    """
    Список разрозненных категорий ремонта -> категории без дублирования
    """

    RULES = [
        ("требует", "без ремонта"),
        ("без ремонта", "без ремонта"),
        ("нет ремонта", "без ремонта"),
        ("евро", "евроремонт"),
        ("косм", "косметический"),
        ("дизайн", "дизайнерский"),
        ("авторск", "дизайнерский"),
    ]

    def fit(self, X, y=None):
        return self

    def transform(self, X: pd.Series):
        X = X.copy()
        X = X.str.lower().str.strip()

        def replace_cat(s: str | None):
            if s is np.nan:
                return s
            for rule in self.RULES:
                if s.startswith(rule[0]):
                    return rule[1]
            # в случае если в тесте появятся незнакомые значения
            return np.nan

        return X.apply(replace_cat)


class UnitsToMeters(BaseEstimator, TransformerMixin):
    
    def fit(self, X, y=None):
        return self

    def transform(self, X, cm_threshold=10.0):
        X = X.copy()
        mask = X > cm_threshold          # считаем, что это сантиметры
        X[mask] = X[mask] / 100.0
        return X

# --- чистка таргета от испорченных значений ---------------------------------
CORRUPT_RENT_THRESHOLD = 200_000  # пустой зазор между здоровыми (<=149500) и испорченными (>=402000)


def drop_corrupt_rent(
    train: pd.DataFrame,
    target: pd.Series,
    threshold: float = CORRUPT_RENT_THRESHOLD,
) -> tuple[pd.DataFrame, pd.Series]:
    """Убирает из train строки с испорченной меткой; train и target остаются синхронными."""
    keep = ~(target > threshold)
    return train.loc[keep].copy(), target.loc[keep].copy()


class FloorFeatures(BaseEstimator, TransformerMixin):
    """Чистка этажности и производные признаки этажа (без обучения).

    - floors_total == 0 -> NaN: сентинел «не указано», дома без этажей не бывает;
    - floor > floors_total -> floors_total = NaN: противоречие в данных;
    - floor_bin: 1 / 2-5 / 6+ (границы по данным: медианы 19000 / 21000 / 23000);
    - is_first_floor, is_last_floor — флаги крайних этажей.
    """

    BINS = [0, 1, 5, float("inf")]
    LABELS = ["1", "2-5", "6+"]

    def fit(self, X, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        floor, total = X["floor"], X["floors_total"]

        total = total.mask(total == 0).mask(floor > total)
        X["floors_total"] = total

        X["floor_bin"] = pd.cut(floor, bins=self.BINS, labels=self.LABELS).astype("category")
        X["is_first_floor"] = (floor == 1).astype("int8")
        X["is_last_floor"] = (floor == total).astype("int8")
        return X


class DistanceSaturation(BaseEstimator, TransformerMixin):
    """Обрезка расстояний в точке насыщения и флаг «далеко» (без обучения).

    После порога цена от расстояния уже не зависит, поэтому линейной модели
    незачем тратить наклон на плоский участок. Пороги принимаются словарём
    {колонка: порог}, чтобы применять к metro_distance_m и distance_to_center_km
    по отдельности и одинаково к train, val и тесту.
    """

    def __init__(self, caps=None):
        self.caps = caps

    def fit(self, X, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for column, cap in (self.caps or {}).items():
            if column not in X.columns:
                continue
            X[f"{column}_capped"] = X[column].clip(upper=cap)
            X[f"{column}_is_far"] = (X[column] > cap).astype("int8")
        return X


class AreaConsistency(BaseEstimator, TransformerMixin):
    """Инвариант планировки: общая площадь не меньше суммы жилой и кухни (без обучения).

    В данных есть строки, где living_area + kitchen_area > total_area. Правим
    total_area до суммы: распределение не сдвигается (медиана 46.9 -> 47.0),
    связь с таргетом та же, зато отношения living/total и kitchen/total
    перестают превышать 1.
    """

    def __init__(self, tolerance: float = 0.05):
        self.tolerance = tolerance

    def fit(self, X, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        total = X["total_area"]
        parts = X["living_area"] + X["kitchen_area"]
        inconsistent = (parts > total + self.tolerance).fillna(False)
        X["total_area"] = total.mask(inconsistent, parts)
        return X
