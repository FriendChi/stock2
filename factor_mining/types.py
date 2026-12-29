from dataclasses import dataclass, field

import numpy as np


FIELD_TYPE_PRICE = "price"
FIELD_TYPE_RETURN = "return"
FIELD_TYPE_VOLUME = "volume"
FIELD_TYPE_RATIO = "ratio"
FIELD_TYPE_OTHER = "other"
FIELD_TYPE_LIST = [
    FIELD_TYPE_PRICE,
    FIELD_TYPE_RETURN,
    FIELD_TYPE_VOLUME,
    FIELD_TYPE_RATIO,
    FIELD_TYPE_OTHER,
]

MODE_TIME_SERIES = "time_series"
MODE_CROSS_SECTIONAL = "cross_sectional"
MODE_LIST = [MODE_TIME_SERIES, MODE_CROSS_SECTIONAL]

STATUS_REJECTED = "rejected"
STATUS_CANDIDATE = "candidate"
STATUS_VALIDATED = "validated"
STATUS_ACTIVE = "active"
STATUS_DEPRECATED = "deprecated"
STATUS_LIST = [
    STATUS_REJECTED,
    STATUS_CANDIDATE,
    STATUS_VALIDATED,
    STATUS_ACTIVE,
    STATUS_DEPRECATED,
]


@dataclass
class FactorPanel:
    dates: np.ndarray
    codes: list
    fields: dict
    field_types: dict
    target_field: str
    meta: dict = field(default_factory=dict)

    @property
    def T(self):
        return int(len(self.dates))

    @property
    def N(self):
        return int(len(self.codes))

    def target_price(self):
        return self.fields[self.target_field]
