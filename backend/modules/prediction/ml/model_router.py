"""Routes independent prediction inputs to their model modules."""

from functools import lru_cache

from PIL import Image

from backend.modules.prediction.ml.image_model import ImagePredictionModel
from backend.modules.prediction.ml.text_model import TextPredictionModel


@lru_cache(maxsize=1)
def shared_text_model() -> TextPredictionModel:
    """The one copy used by every request, so the model file is read only once."""
    return TextPredictionModel()


@lru_cache(maxsize=1)
def shared_image_model() -> ImagePredictionModel:
    """The one copy used by every request, so the model file is read only once."""
    return ImagePredictionModel()


class AIModelRouter:
    def __init__(
        self,
        text_model: TextPredictionModel | None = None,
        image_model: ImagePredictionModel | None = None,
    ) -> None:
        self.text_model = text_model or shared_text_model()
        self.image_model = image_model or shared_image_model()

    def predict_text(self, features: dict) -> tuple[str, float]:
        return self.text_model.predict(features)

    def important_text_features(self) -> set[str]:
        return self.text_model.important_features()

    def predict_image(self, image: Image.Image) -> tuple[str, float]:
        return self.image_model.predict(image)
