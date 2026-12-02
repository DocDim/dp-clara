import json
import math
from dataclasses import dataclass


def _validate_column_name(name: str) -> None:
    if not name or "\x00" in name:
        raise ValueError("column names must be non-empty strings without NUL")


@dataclass(frozen=True)
class NumericBound:
    name: str
    min_val: float
    max_val: float
    is_integer: bool = False

    def __post_init__(self) -> None:
        _validate_column_name(self.name)
        if not math.isfinite(self.min_val) or not math.isfinite(self.max_val):
            raise ValueError(f"bounds for {self.name!r} must be finite")
        if self.min_val >= self.max_val:
            raise ValueError(f"min_val must be smaller than max_val for {self.name!r}")


@dataclass(frozen=True)
class CategoricalDomain:
    name: str
    allowed_categories: tuple[str, ...]

    def __post_init__(self) -> None:
        _validate_column_name(self.name)
        categories = tuple(self.allowed_categories)
        if not categories:
            raise ValueError(f"categorical domain {self.name!r} cannot be empty")
        if any(not isinstance(value, str) for value in categories):
            raise ValueError("categorical values must be strings")
        if len(set(categories)) != len(categories):
            raise ValueError(f"categorical domain {self.name!r} contains duplicates")
        object.__setattr__(self, "allowed_categories", categories)


@dataclass(frozen=True)
class PublicSchema:
    numeric: tuple[NumericBound, ...]
    categorical: tuple[CategoricalDomain, ...]

    def __post_init__(self) -> None:
        numeric = tuple(self.numeric)
        categorical = tuple(self.categorical)
        names = [column.name for column in numeric + categorical]
        if not names:
            raise ValueError("PublicSchema must contain at least one column")
        if len(names) != len(set(names)):
            raise ValueError("PublicSchema column names must be unique")
        object.__setattr__(self, "numeric", numeric)
        object.__setattr__(self, "categorical", categorical)

    def to_json(self) -> str:
        return json.dumps(
            {
                "numeric": [
                    {
                        "name": column.name,
                        "min": column.min_val,
                        "max": column.max_val,
                        "is_integer": column.is_integer,
                    }
                    for column in self.numeric
                ],
                "categorical": [
                    {
                        "name": column.name,
                        "allowed_categories": list(column.allowed_categories),
                    }
                    for column in self.categorical
                ],
            },
            allow_nan=False,
            separators=(",", ":"),
        )
