"""Member 3 (Bui Tien Hung) - emotion recognition models trained on FER-2013."""

from smartattend.emotion.inference import TorchEmotionClassifier, ema_smooth

__all__ = ["TorchEmotionClassifier", "ema_smooth"]
