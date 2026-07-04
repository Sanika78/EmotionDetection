import json
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelBinarizer
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.utils import to_categorical

from config import (
    DATASET_PATH,
    EPOCHS,
    BATCH_SIZE,
    MODEL_PATH,
    TOKENIZER_PATH,
    LABELS_PATH,
    METRICS_PATH,
    STATIC_IMAGES_DIR,
    TEST_SIZE,
    RANDOM_STATE,
    EMOTION_LABELS,
)
from model import EmotionModelBuilder
from preprocess import TextPreprocessor

warnings.filterwarnings("ignore")


class EmotionTrainer:
    def __init__(self):
        self.preprocessor = TextPreprocessor()
        self.model_builder = EmotionModelBuilder()
        self.dataset_path = DATASET_PATH
        self.labels = []

    def ensure_dataset(self) -> None:
        if self.dataset_path.exists():
            return

        sample_rows = [
            ("I am so happy today and feeling joyful", "joy"),
            ("I feel amazing and excited about life", "joy"),
            ("The good news made me smile all day", "joy"),
            ("I love spending time with my family", "love"),
            ("My heart feels warm and full of affection", "love"),
            ("I adore this beautiful moment", "love"),
            ("I feel very sad and lonely tonight", "sadness"),
            ("This loss hurts deeply and I feel empty", "sadness"),
            ("Everything seems gloomy and hopeless", "sadness"),
            ("I am furious and cannot control my anger", "anger"),
            ("This situation makes me feel annoyed and upset", "anger"),
            ("I hate this unfair treatment", "anger"),
            ("I am scared of what might happen next", "fear"),
            ("The dark room made me tremble with fear", "fear"),
            ("I feel anxious and worried about the future", "fear"),
            ("Wow that was unexpected and surprising", "surprise"),
            ("I did not expect such a sudden twist", "surprise"),
            ("That news came as a complete surprise", "surprise"),
            ("I am delighted to receive this opportunity", "joy"),
            ("This achievement fills me with happiness", "joy"),
            ("I feel grateful and cheerful today", "joy"),
            ("I cherish your kindness and love", "love"),
            ("My heart is full of devotion and care", "love"),
            ("I feel connected and deeply affectionate", "love"),
            ("I am crying because this is so painful", "sadness"),
            ("The silence makes me feel miserable", "sadness"),
            ("I feel broken and overwhelmed", "sadness"),
            ("I am so irritated by this noise", "anger"),
            ("This rude comment made me angry", "anger"),
            ("I resent this unfair behavior", "anger"),
            ("I am trembling because I am so afraid", "fear"),
            ("That loud sound scared me badly", "fear"),
            ("I feel nervous and panicked", "fear"),
            ("That was astonishing and truly unexpected", "surprise"),
            ("I did not see this coming at all", "surprise"),
            ("The sudden change left me shocked", "surprise"),
            ("I am thrilled by this wonderful result", "joy"),
            ("The celebration made me feel hopeful and joyful", "joy"),
            ("I feel wonderful and optimistic", "joy"),
            ("I treasure every moment with you", "love"),
            ("Your support means so much to me", "love"),
            ("I feel warm affection for my friends", "love"),
            ("I feel crushed by this terrible news", "sadness"),
            ("The disappointment left me in tears", "sadness"),
            ("I am deeply hurt by this", "sadness"),
            ("I am fed up with this endless argument", "anger"),
            ("This frustration is making me furious", "anger"),
            ("I cannot stand this disrespect", "anger"),
            ("I feel haunted by this nightmare", "fear"),
            ("The uncertainty makes me uneasy", "fear"),
            ("I am afraid of failing again", "fear"),
            ("That twist was unbelievable", "surprise"),
            ("I was stunned by the sudden reveal", "surprise"),
            ("The unexpected event left me speechless", "surprise"),
        ]
        sample_df = pd.DataFrame(sample_rows, columns=["text", "emotion"])
        self.dataset_path.parent.mkdir(parents=True, exist_ok=True)
        sample_df.to_csv(self.dataset_path, index=False)

    def load_dataset(self) -> pd.DataFrame:
        self.ensure_dataset()
        df = pd.read_csv(self.dataset_path)
        if "text" not in df.columns or "emotion" not in df.columns:
            raise ValueError("Dataset must contain text and emotion columns.")
        df = df[["text", "emotion"]].dropna().reset_index(drop=True)
        df["emotion"] = df["emotion"].astype(str).str.lower()
        df = df[df["emotion"].isin(["joy", "sadness", "anger", "fear", "love", "surprise"])]
        return df

    def prepare_data(self, df: pd.DataFrame):
        texts = df["text"].tolist()
        labels = df["emotion"].tolist()
        available_labels = [label for label in EMOTION_LABELS if label in set(labels)]
        self.labels = available_labels
        tokenizer = self.preprocessor.fit_tokenizer(texts)
        sequences = self.preprocessor.texts_to_sequences(texts)
        padded = self.preprocessor.pad_sequences(sequences)

        encoded_labels = np.zeros((len(labels), len(self.labels)), dtype=np.int32)
        label_to_index = {label: idx for idx, label in enumerate(self.labels)}
        label_indices = np.array([label_to_index[label] for label in labels], dtype=np.int32)
        for idx, label in enumerate(labels):
            encoded_labels[idx, label_to_index[label]] = 1

        self.preprocessor.save_tokenizer(tokenizer, str(TOKENIZER_PATH))
        with open(LABELS_PATH, "w", encoding="utf-8") as handler:
            json.dump(self.labels, handler, ensure_ascii=False, indent=2)
        return padded, encoded_labels, label_indices

    def train(self) -> dict:
        df = self.load_dataset()
        X, y, label_indices = self.prepare_data(df)
        X_train, X_test, y_train, y_test, _, _ = train_test_split(
            X, y, label_indices, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=label_indices
        )

        model = self.model_builder.build()
        callbacks = [
            EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
            ModelCheckpoint(str(MODEL_PATH.with_suffix(".ckpt.keras")), monitor="val_accuracy", save_best_only=True),
        ]

        history = model.fit(
            X_train,
            y_train,
            validation_split=0.2,
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            callbacks=callbacks,
            verbose=1,
        )

        model.save(str(MODEL_PATH))
        model.save_weights(str(MODEL_PATH.with_suffix(".weights.h5")))

        test_predictions = model.predict(X_test, verbose=0)
        y_pred = np.argmax(test_predictions, axis=1)
        y_true = np.argmax(y_test, axis=1)

        metrics = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
            "f1_score": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
            "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
            "classification_report": classification_report(y_true, y_pred, target_names=self.labels, output_dict=True),
        }

        os.makedirs(STATIC_IMAGES_DIR, exist_ok=True)
        self._save_plots(history.history)
        with open(METRICS_PATH, "w", encoding="utf-8") as handler:
            json.dump(metrics, handler, ensure_ascii=False, indent=2)

        return {
            "history": history.history,
            "metrics": metrics,
        }

    def _save_plots(self, history: dict) -> None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.figure(figsize=(10, 4))
        plt.subplot(1, 2, 1)
        plt.plot(history["accuracy"], label="Training Accuracy")
        plt.plot(history["val_accuracy"], label="Validation Accuracy")
        plt.title("Accuracy")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.legend()

        plt.subplot(1, 2, 2)
        plt.plot(history["loss"], label="Training Loss")
        plt.plot(history["val_loss"], label="Validation Loss")
        plt.title("Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()

        plt.tight_layout()
        plt.savefig(STATIC_IMAGES_DIR / "training_history.png")
        plt.close()


if __name__ == "__main__":
    trainer = EmotionTrainer()
    result = trainer.train()
    print("Training completed successfully.")
    print(json.dumps(result["metrics"], indent=2))
