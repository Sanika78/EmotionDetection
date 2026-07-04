from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset" / "emotion_dataset.csv"
MODEL_PATH = BASE_DIR / "saved_model" / "emotion_model.keras"
TOKENIZER_PATH = BASE_DIR / "tokenizer" / "tokenizer.json"
LABELS_PATH = BASE_DIR / "tokenizer" / "labels.json"
HISTORY_DB_PATH = BASE_DIR / "emotion_history.db"
STATIC_IMAGES_DIR = BASE_DIR / "static" / "images"
METRICS_PATH = BASE_DIR / "models" / "metrics.json"

MAX_LEN = 50
EPOCHS = 15
BATCH_SIZE = 32
TEST_SIZE = 0.2
RANDOM_STATE = 42
VOCAB_SIZE = 5000
EMBEDDING_DIM = 128
NUM_CLASSES = 6

EMOTION_LABELS = ["joy", "sadness", "anger", "fear", "love", "surprise"]
EMOTION_DISPLAY = {
    "joy": {"label": "Joy", "emoji": "😊"},
    "sadness": {"label": "Sadness", "emoji": "😢"},
    "anger": {"label": "Anger", "emoji": "😠"},
    "fear": {"label": "Fear", "emoji": "😨"},
    "love": {"label": "Love", "emoji": "❤️"},
    "surprise": {"label": "Surprise", "emoji": "😲"},
}
