import json
from pathlib import Path
from typing import Dict, List

import numpy as np
from tensorflow.keras.models import load_model

from config import LABELS_PATH, MODEL_PATH, TOKENIZER_PATH, EMOTION_DISPLAY
from model import EmotionModelBuilder
from preprocess import TextPreprocessor


class EmotionPredictor:
    def __init__(self, model_path: str = str(MODEL_PATH), tokenizer_path: str = str(TOKENIZER_PATH), labels_path: str = str(LABELS_PATH)):
        self.model_path = model_path
        self.tokenizer_path = tokenizer_path
        self.labels_path = labels_path
        self.preprocessor = TextPreprocessor()
        self.model = None
        self.tokenizer = None
        self.labels = []
        self._load_assets()

    def _load_assets(self) -> None:
        model_path = Path(self.model_path)
        weights_path = model_path.with_suffix(".weights.h5")
        try:
            self.model = load_model(model_path)
        except Exception:
            self.model = EmotionModelBuilder().build()
            if weights_path.exists():
                self.model.load_weights(str(weights_path))
            else:
                raise
        self.tokenizer = self.preprocessor.load_tokenizer(self.tokenizer_path)
        with open(self.labels_path, "r", encoding="utf-8") as handler:
            self.labels = json.load(handler)

    def predict(self, text: str) -> Dict[str, object]:
        processed_text = self.preprocessor.preprocess(text)
        sequence = self.tokenizer.texts_to_sequences([processed_text])
        padded = self.preprocessor.pad_sequences(sequence)
        probabilities = self.model.predict(padded, verbose=0)[0]
        predicted_index = int(np.argmax(probabilities))
        predicted_label = self.labels[predicted_index]
        confidence = float(probabilities[predicted_index] * 100)
        display = EMOTION_DISPLAY.get(predicted_label, {"label": predicted_label.title(), "emoji": "✨"})
        return {
            "text": text,
            "emotion": display["label"],
            "emotion_key": predicted_label,
            "confidence": round(confidence, 2),
            "emoji": display["emoji"],
            "probabilities": [round(float(value) * 100, 2) for value in probabilities],
        }
