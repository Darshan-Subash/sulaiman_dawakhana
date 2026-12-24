import asyncio
import math
import unittest
from types import SimpleNamespace

from backend.guardrails.result_protection import missing_values_note
from backend.modules.prediction.ml.text_model import TextPredictionModel
from backend.modules.prediction.service import PredictionService
from backend.shared.preprocessing.text_preprocessing import TEXT_FEATURE_NAMES, preprocess_text


class FakeRouter:
    def __init__(self):
        self.features = None

    def predict_text(self, features):
        self.features = features
        return "Negative", 0.9

    def important_text_features(self):
        return {"platelets", "lymphocytes"}


class MissingValuesTests(unittest.TestCase):
    def test_note_names_only_important_missing_values(self):
        self.assertIsNone(missing_values_note({"missing_fields": ["mpv"], "important_missing_fields": []}))
        self.assertEqual(
            missing_values_note({"important_missing_fields": ["platelets", "lymphocytes"]}),
            "This result was made without your platelets and lymphocytes values. If these "
            "values are given, the accuracy can be higher, because they hold significance "
            "for the model.",
        )

    def test_prediction_records_missing_and_important_missing_values(self):
        router = FakeRouter()
        service = PredictionService(router=router, covid_symptom_model=object())
        values = {name: 1.0 for name in TEXT_FEATURE_NAMES}
        values.update(sex="male", platelets=None, mpv=None)

        result = asyncio.run(service.predict_text(text=None, features=values))

        self.assertIsNone(router.features["platelets"])
        self.assertEqual(result["missing_fields"], ["platelets", "mpv"])
        self.assertEqual(result["important_missing_fields"], ["platelets"])

    def test_complete_values_record_no_missing_fields(self):
        service = PredictionService(router=FakeRouter(), covid_symptom_model=object())
        values = {name: 1.0 for name in TEXT_FEATURE_NAMES}
        values["sex"] = "male"

        result = asyncio.run(service.predict_text(text=None, features=values))

        self.assertNotIn("missing_fields", result)

    def test_model_gets_missing_values_as_nan_for_its_imputer(self):
        model = TextPredictionModel()
        model.features = ["age", "platelets"]
        seen = {}

        def predict(frame):
            seen["row"] = list(frame.iloc[0])
            return [0]

        model.pipeline = SimpleNamespace(predict=predict)
        model.predict({"age": 40.0, "platelets": None})

        self.assertEqual(seen["row"][0], 40.0)
        self.assertTrue(math.isnan(seen["row"][1]))

    def test_importance_above_average_marks_a_feature_important(self):
        model = TextPredictionModel()
        model.features = ["age", "platelets", "mpv", "sex"]
        model.pipeline = SimpleNamespace(feature_importances_=[0.2, 0.5, 0.25, 0.05])

        self.assertEqual(model.important_features(), {"platelets", "mpv"})

    def test_preprocessing_keeps_a_missing_value_missing(self):
        values = {name: 1.0 for name in TEXT_FEATURE_NAMES}
        values.update(sex="female", platelets=None)

        self.assertIsNone(preprocess_text(**values)["platelets"])


if __name__ == "__main__":
    unittest.main()
