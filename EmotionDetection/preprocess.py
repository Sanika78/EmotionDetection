import json
import re
import string
import unicodedata
from typing import List, Optional

from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

from config import EMOTION_LABELS, MAX_LEN, VOCAB_SIZE

try:
    import nltk

    nltk.download("punkt", quiet=True)
    nltk.download("wordnet", quiet=True)
    nltk.download("stopwords", quiet=True)
except Exception:  # pragma: no cover - fallback if NLTK data cannot be downloaded
    pass


class TextPreprocessor:
    def __init__(self, max_len: int = MAX_LEN):
        self.max_len = max_len
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words("english")) if hasattr(stopwords, "words") else self._default_stopwords()

    @staticmethod
    def _default_stopwords() -> set:
        return {
            "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
            "to", "of", "and", "or", "in", "on", "for", "with", "that", "this",
            "it", "as", "at", "by", "from", "my", "i", "me", "we", "you", "he",
            "she", "they", "them", "our", "us", "have", "has", "had", "do", "does",
            "did", "not", "no", "so", "if", "then", "than", "very", "too", "can",
            "could", "should", "would", "may", "might", "will", "just", "about",
            "into", "up", "down", "out", "over", "under", "after", "before"
        }

    def clean_text(self, text: str) -> str:
        if not isinstance(text, str):
            return ""
        text = unicodedata.normalize("NFKD", text)
        text = text.lower()
        text = re.sub(r"http\S+|www\.\S+", " ", text)
        text = re.sub(r"[^a-zA-Z\s]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def remove_stopwords(self, text: str) -> str:
        tokens = text.split()
        filtered = [token for token in tokens if token not in self.stop_words]
        return " ".join(filtered)

    def lemmatize(self, text: str) -> str:
        tokens = text.split()
        lemmas = [self.lemmatizer.lemmatize(token) for token in tokens]
        return " ".join(lemmas)

    def preprocess(self, text: str) -> str:
        text = self.clean_text(text)
        text = self.remove_stopwords(text)
        text = self.lemmatize(text)
        return text

    def preprocess_batch(self, texts: List[str]) -> List[str]:
        return [self.preprocess(text) for text in texts]

    def fit_tokenizer(self, texts: List[str]) -> Tokenizer:
        cleaned_texts = self.preprocess_batch(texts)
        tokenizer = Tokenizer(num_words=VOCAB_SIZE, oov_token="<OOV>")
        tokenizer.fit_on_texts(cleaned_texts)
        self.tokenizer = tokenizer
        return tokenizer

    def texts_to_sequences(self, texts: List[str]) -> List[List[int]]:
        cleaned_texts = self.preprocess_batch(texts)
        if not hasattr(self, "tokenizer"):
            raise ValueError("Tokenizer has not been fitted yet.")
        return self.tokenizer.texts_to_sequences(cleaned_texts)

    def pad_sequences(self, sequences: List[List[int]]) -> List[List[int]]:
        return pad_sequences(sequences, maxlen=self.max_len, padding="post", truncating="post")

    def save_tokenizer(self, tokenizer: Tokenizer, path: str) -> None:
        payload = {
            "word_index": tokenizer.word_index,
            "num_words": tokenizer.num_words,
            "oov_token": tokenizer.oov_token,
        }
        with open(path, "w", encoding="utf-8") as handler:
            json.dump(payload, handler, ensure_ascii=False, indent=2)

    def load_tokenizer(self, path: str) -> Tokenizer:
        with open(path, "r", encoding="utf-8") as handler:
            payload = json.load(handler)
        tokenizer = Tokenizer(num_words=payload.get("num_words", VOCAB_SIZE), oov_token=payload.get("oov_token", "<OOV>"))
        tokenizer.word_index = payload.get("word_index", {})
        tokenizer.index_word = {index: word for word, index in tokenizer.word_index.items()}
        self.tokenizer = tokenizer
        return tokenizer

    def encode_labels(self, labels: List[str]) -> List[int]:
        label_to_index = {label: idx for idx, label in enumerate(EMOTION_LABELS)}
        return [label_to_index[label.lower()] for label in labels]
