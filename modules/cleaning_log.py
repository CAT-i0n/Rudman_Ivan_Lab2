from copy import copy
from pathlib import Path

import pandas as pd


class CleaningLog:
    """
    Класс для автоматизации ведения журнала изменений данных
    """

    def __init__(self):
        self.records: list = []
        self.log_columns = [
            "field",
            "issue",
            "scope",
            "n_rows",
            "value_before",
            "action",
            "value_after",
            "rationale",
        ]

    def add_record(
        self,
        field: str,
        issue: str,
        scope: str,
        n_rows: str,
        value_before: str,
        action: str,
        value_after: str,
        rationale: str,
    ) -> None:
        record = copy(locals())
        del record["self"]
        self.records.append(record.values())

    def get_df(self) -> pd.DataFrame:
        return pd.DataFrame(data=self.records, columns=self.log_columns)

    def save_log(self, path: Path) -> pd.DataFrame:
        log = pd.DataFrame(data=self.records, columns=self.log_columns)
        log.to_csv(path, index=False)
        return log
