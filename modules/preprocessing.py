from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import pandas as pd
import numpy as np


class StatelessMixin:
    """Миксин для трансформеров без обучения.

    sklearn проверяет, «обучен» ли шаг пайплайна, по наличию атрибутов с
    подчёркиванием на конце. У правил без обучения таких атрибутов нет, поэтому
    сообщаем sklearn, что трансформер всегда готов к работе.
    """

    def __sklearn_is_fitted__(self) -> bool:
        return True


class ParseTypes(StatelessMixin, BaseEstimator, TransformerMixin):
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
        X = X.replace("", np.nan)  # пустые строки из выгрузки -> настоящие пропуски
        X[self.num_comma] = (
            X[self.num_comma]
            .apply(lambda s: pd.to_numeric(s.str.replace(",", ".", regex=False), errors="coerce"))
            .astype("float64")
        )
        X[self.num_plain] = X[self.num_plain].apply(pd.to_numeric, errors="coerce").astype("float64")
        X[self.int_null] = X[self.int_null].apply(pd.to_numeric, errors="coerce").astype("Int64")
        X["rooms"] = X["rooms"].replace({"студия": 0}).pipe(pd.to_numeric, errors="coerce")
        X[self.bool_cols] = X[self.bool_cols].apply(lambda s: s.map({"1": True, "0": False}))
        X["publication_date"] = pd.to_datetime(X["publication_date"], errors="coerce")
        X[self.cat_cols] = X[self.cat_cols].astype("category")
        return X


def parse_rent(rent: pd.Series) -> pd.Series:
    """Преобразование таргета в числовой тип.

    Убирает любые пробельные разделители (включая неразрывный пробел) и
    корректно работает как со строковым, так и с уже числовым рядом.
    """
    rent = pd.Series(rent).astype("string")
    return pd.to_numeric(rent.str.replace(r"\s+", "", regex=True), errors="coerce")


class RenovationCatResolver(StatelessMixin, BaseEstimator, TransformerMixin):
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
        def replace_cat(value):
            # пропуски, pd.NA и нестроковые значения -> NaN, без AttributeError
            if not isinstance(value, str):
                return np.nan
            text = value.lower().strip()
            for prefix, label in self.RULES:
                if text.startswith(prefix):
                    return label
            # в случае если в тесте появятся незнакомые значения
            return np.nan

        return pd.Series(X).map(replace_cat)


class UnitsToMeters(StatelessMixin, BaseEstimator, TransformerMixin):
    def __init__(self, cm_threshold: float = 10.0):
        self.cm_threshold = cm_threshold

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        mask = X > self.cm_threshold  # считаем, что это сантиметры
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


class FloorFeatures(StatelessMixin, BaseEstimator, TransformerMixin):
    """Чистка этажности и производные признаки этажа (без обучения).

    - floors_total == 0 -> NaN: сентинел «не указано», дома без этажей не бывает;
    - floor > floors_total -> floors_total = NaN: противоречие в данных;
    - floor_bin: 1 / 2-5 / 6+ (границы по данным: медианы 19000 / 21000 / 23500);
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


class DistanceSaturation(StatelessMixin, BaseEstimator, TransformerMixin):
    """Обрезка расстояний в точке насыщения и флаг «далеко» (без обучения).

    После порога наклон заметно меньше, поэтому линейной модели незачем тратить
    наклон на дальний участок. Пороги принимаются словарём {колонка: порог},
    чтобы применять к metro_distance_m и distance_to_center_km по отдельности и
    одинаково к train, val и тесту.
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


class AreaConsistency(StatelessMixin, BaseEstimator, TransformerMixin):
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


class StructuralMissingRules(StatelessMixin, BaseEstimator, TransformerMixin):
    """Правила заполнения, выбранные в разделе 4 (без обучения).

    - kitchen_area = 0 для студий: у студии нет отдельной кухни;
    - parking: пропуск -> «нет», потому что распределение пропусков совпадает с этой категорией;
    - max_tenants: пропуск -> rooms + 1 (медиана признака внутри каждой группы комнат).
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()

        studios = X["rooms"].eq(0)
        X.loc[studios, "kitchen_area"] = X.loc[studios, "kitchen_area"].fillna(0)

        if "parking" in X.columns:
            parking = X["parking"]
            if isinstance(parking.dtype, pd.CategoricalDtype):
                if "нет" not in parking.cat.categories:
                    parking = parking.cat.add_categories(["нет"])
            X["parking"] = parking.fillna("нет")

        X["max_tenants"] = X["max_tenants"].fillna(X["rooms"] + 1).astype("Int64")
        return X


LOG_FEATURES = [
    "log_total_area",
    "log_distance_to_center",
    "log_metro_distance",
]


class LogFeatures(StatelessMixin, BaseEstimator, TransformerMixin):
    """Логарифмы положительных признаков (без обучения).

    Правые хвосты площади и расстояний сжимаются log1p, а связь с таргетом
    становится ближе к линейной в лог-шкале. По умолчанию трансформер не
    включён в пайплайн: DomainCleaning(use_logs=True).
    """

    MAP = {
        "total_area": "log_total_area",
        "distance_to_center_km": "log_distance_to_center",
        "metro_distance_m": "log_metro_distance",
    }

    def fit(self, X, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for src, dst in self.MAP.items():
            X[dst] = np.log1p(X[src].astype(float).clip(lower=0))
        return X


class DomainCleaning(StatelessMixin, BaseEstimator, TransformerMixin):
    """Все правила без обучения, собранные в разделах 2.2–2.4, 3.7, 3.8 и 4."""

    def __init__(self, metro_cap: float = 4000, center_cap: float = 10.0, use_logs: bool = False):
        self.metro_cap = metro_cap
        self.center_cap = center_cap
        self.use_logs = use_logs

    def fit(self, X, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X["renovation"] = RenovationCatResolver().transform(X["renovation"])
        X["ceiling_height"] = UnitsToMeters().transform(X["ceiling_height"])
        X = AreaConsistency().transform(X)
        X = FloorFeatures().transform(X)
        X = DistanceSaturation(
            {"metro_distance_m": self.metro_cap, "distance_to_center_km": self.center_cap}
        ).transform(X)
        X = StructuralMissingRules().transform(X)
        # getattr: старые joblib-артефакты DomainCleaning не содержат use_logs
        if getattr(self, "use_logs", False):
            X = LogFeatures().transform(X)
        return X


NUM_FEATURES = [
    "total_area",
    "living_area",
    "kitchen_area",
    "ceiling_height",
    "owner_rating",
    "response_time_hours",
    "year_built",
    "balcony",
    "max_tenants",
    "floors_total",
    "floor",
    "rooms",
    "metro_distance_m_capped",
    "metro_distance_m_is_far",
    "distance_to_center_km_capped",
    "distance_to_center_km_is_far",
    "is_first_floor",
    "is_last_floor",
    "elevator",
    "appliances",
    "pets_allowed",
]

# индикатор пропуска ставим только там, где он не дублирует другой признак
# (floors_total: этажность неизвестна, и это не восстановимо из других колонок);
# owner_rating не индицируем, потому что пропуск == seller_type == 'агентство'
NUM_FEATURES_WITH_INDICATOR = ["floors_total"]

CAT_FEATURES = [
    "district",
    "house_type",
    "renovation",
    "furniture",
    "parking",
    "seller_type",
    "floor_bin",
]


def read_raw(path) -> pd.DataFrame:
    """Чтение сырой выгрузки: тот же формат, что в разделе 1."""
    return pd.read_csv(path, sep=";", dtype=str, keep_default_na=False, encoding="utf-8")


def build_preprocessor(
    num_features=None, cat_features=None, use_logs: bool = False
) -> ColumnTransformer:
    """Пайплайн предобработки: принимает сырой DataFrame, отдаёт матрицу признаков.

    Числовые без индикатора: медиана по train, затем масштабирование.
    Числовые с индикатором: только NUM_FEATURES_WITH_INDICATOR (floors_total),
    чтобы не плодить индикаторы, дублирующие другие признаки (owner_rating).
    Категориальные: константа «не указано», затем OneHotEncoder с min_frequency.
    use_logs=True добавляет LOG_FEATURES; тогда DomainCleaning тоже должен быть
    создан с use_logs=True.
    """
    num = list(NUM_FEATURES if num_features is None else num_features)
    cat = CAT_FEATURES if cat_features is None else cat_features
    if use_logs:
        num += [c for c in LOG_FEATURES if c not in num]
    num_with_indicator = [c for c in num if c in NUM_FEATURES_WITH_INDICATOR]
    num_plain = [c for c in num if c not in NUM_FEATURES_WITH_INDICATOR]

    def numeric_branch(add_indicator: bool) -> Pipeline:
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median", add_indicator=add_indicator)),
                ("scaler", StandardScaler()),
            ]
        )

    transformers = []
    if num_plain:
        transformers.append(("num", numeric_branch(add_indicator=False), num_plain))
    if num_with_indicator:
        transformers.append(("num_ind", numeric_branch(add_indicator=True), num_with_indicator))
    transformers.append(
        (
            "cat",
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="constant", fill_value="не указано")),
                    (
                        "encoder",
                        OneHotEncoder(
                            handle_unknown="infrequent_if_exist",
                            min_frequency=0.01,
                            drop="first",
                        ),
                    ),
                ]
            ),
            cat,
        )
    )

    return ColumnTransformer(transformers, remainder="drop")
