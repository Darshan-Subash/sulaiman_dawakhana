"""Convert structured text-model input into exact training feature names."""

import json
from typing import Any


TEXT_FEATURE_NAMES = [
    "sex", "age", "leukocytes", "neutrophilsP", "lymphocytesP",
    "monocytesP", "eosinophilsP", "basophilsP", "neutrophils",
    "lymphocytes", "monocytes", "eosinophils", "basophils",
    "redbloodcells", "mcv", "mch", "mchc", "rdwP", "hemoglobin",
    "hematocritP", "platelets", "mpv",
]

# The chat may run the model once at least this many of the 22 values are known.
# The model fills a missing value with its training median, so too many gaps
# would make the result mostly guesswork.
MIN_VALUES_FOR_PREDICTION = 11


def given_fields(values: dict[str, Any]) -> list[str]:
    return [name for name in TEXT_FEATURE_NAMES if values.get(name) is not None]


def missing_fields(values: dict[str, Any]) -> list[str]:
    return [name for name in TEXT_FEATURE_NAMES if values.get(name) is None]


def enough_values_to_predict(values: dict[str, Any]) -> bool:
    return len(given_fields(values)) >= MIN_VALUES_FOR_PREDICTION


# Each absolute count with the percentage it can be calculated from.
ABSOLUTE_COUNT_SOURCES = {
    "neutrophils": "neutrophilsP",
    "lymphocytes": "lymphocytesP",
    "monocytes": "monocytesP",
    "eosinophils": "eosinophilsP",
    "basophils": "basophilsP",
}

# The model was trained on white cells per uL (WBC 6,040) and on red cells and
# platelets in thousands per uL (5,400 and 260). Labs also print white cells in
# thousands (6.04), red cells in millions (5.4) and platelets in full (260,000).
# The scales are far enough apart to tell which one was used from the size.
_IN_THOUSANDS_BELOW = {
    "leukocytes": 100,
    "neutrophils": 30,
    "lymphocytes": 30,
    "monocytes": 10,
    "eosinophils": 5,
    "basophils": 1,
    "redbloodcells": 100,
}
_FULL_COUNT_ABOVE = {"redbloodcells": 100_000, "platelets": 2_000}


def to_model_units(name: str, value: float) -> float:
    """Convert a cell count, as printed by the lab, to the unit the model expects."""
    if value < _IN_THOUSANDS_BELOW.get(name, 0):
        return value * 1000
    if value > _FULL_COUNT_ABOVE.get(name, float("inf")):
        return value / 1000
    return value


def calculate_absolute_counts(values: dict[str, Any]) -> dict[str, float]:
    """WBC x percentage for each white cell, in the same unit as the WBC."""
    total = values.get("leukocytes")
    if total is None:
        return {}
    return {
        name: round(total * values[percentage] / 100, 4)
        for name, percentage in ABSOLUTE_COUNT_SOURCES.items()
        if values.get(percentage) is not None
    }


def preprocess_text(text: str | None = None, **features: Any) -> dict[str, Any]:
    values: dict[str, Any] = dict(features)
    if text:
        try:
            parsed = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            parsed = None
        if isinstance(parsed, dict):
            values.update(parsed)
        elif not values:
            raise ValueError(
                "Text predictions require structured JSON or all blood-count fields."
            )

    missing = [name for name in TEXT_FEATURE_NAMES if name not in values]
    if missing:
        raise ValueError(f"Missing text model features: {', '.join(missing)}")

    result: dict[str, Any] = {}
    for name in TEXT_FEATURE_NAMES:
        value = values[name]
        if value is None:
            # Not available; the model's imputer fills it in.
            result[name] = None
        elif name == "sex":
            if isinstance(value, str):
                normalized = value.strip().lower()
                if normalized in {"male", "m", "1", "true"}:
                    result[name] = 1
                elif normalized in {"female", "f", "0", "false"}:
                    result[name] = 0
                else:
                    raise ValueError("sex must be male/female or 0/1")
            else:
                result[name] = float(value)
        else:
            result[name] = to_model_units(name, float(value))
    return result
