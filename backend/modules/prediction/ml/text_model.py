"""COVID-19 blood-count pipeline inference."""

import threading
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_TEXT_MODEL_PATH = PROJECT_ROOT / "trained_models" / "covid_text_model" / "covid(text).joblib"


class TextPredictionModel:
    def __init__(self, model_path: str | Path = DEFAULT_TEXT_MODEL_PATH) -> None:
        self.model_path = Path(model_path)
        self.pipeline: Any = None
        self.features: list[str] = []
        # One copy is shared by all requests; load it once and run one prediction
        # at a time, so concurrent requests cannot load it twice or race.
        self._lock = threading.RLock()

    def load(self) -> None:
        if self.pipeline is not None:
            return
        with self._lock:
            if self.pipeline is not None:
                return
            if not self.model_path.is_file():
                raise FileNotFoundError(f"Text model not found: {self.model_path}")
            import joblib

            bundle = joblib.load(self.model_path)
            self.features = list(bundle["features"])
            self.pipeline = bundle["model"]

    def predict(self, features: dict[str, Any]) -> tuple[str, float]:
        with self._lock:
            return self._predict(features)

    def important_features(self) -> set[str]:
        """Features that weigh more than average in the trained model.

        A missing value is filled with the training median, so leaving out one of
        these makes the result noticeably less reliable. If the model does not
        report importances, every feature is treated as important.
        """
        with self._lock:
            self.load()
            estimator = self.pipeline
            if hasattr(estimator, "steps"):
                estimator = estimator.steps[-1][1]
            importances = getattr(estimator, "feature_importances_", None)
            if importances is None or len(importances) != len(self.features):
                return set(self.features)
            average = 1 / len(self.features)
            return {
                name
                for name, weight in zip(self.features, importances)
                if float(weight) >= average
            }

    def _predict(self, features: dict[str, Any]) -> tuple[str, float]:
        import pandas as pd

        self.load()
        missing = [name for name in self.features if name not in features]
        if missing:
            raise ValueError(f"Missing text model features: {', '.join(missing)}")

        # A value given as None was not available; the pipeline's imputer fills it in.
        row = [float("nan") if features[name] is None else features[name] for name in self.features]
        frame = pd.DataFrame([row], columns=self.features)
        predicted = int(self.pipeline.predict(frame)[0])
        label = "Positive" if predicted == 1 else "Negative"

        confidence = None
        if hasattr(self.pipeline, "predict_proba"):
            probabilities = self.pipeline.predict_proba(frame)[0]
            classes = list(getattr(self.pipeline, "classes_", [0, 1]))
            try:
                confidence = float(probabilities[classes.index(predicted)])
            except (ValueError, IndexError):
                confidence = None
        if confidence is None:
            confidence = 1.0
        return label, confidence
