from tensorflow.keras import layers, models

from config import EMBEDDING_DIM, MAX_LEN, NUM_CLASSES, VOCAB_SIZE


class EmotionModelBuilder:
    def __init__(self, vocab_size: int = VOCAB_SIZE, max_len: int = MAX_LEN, num_classes: int = NUM_CLASSES):
        self.vocab_size = vocab_size
        self.max_len = max_len
        self.num_classes = num_classes

    def build(self):
        model = models.Sequential([
            layers.Input(shape=(self.max_len,)),
            layers.Embedding(input_dim=self.vocab_size, output_dim=EMBEDDING_DIM),
            layers.Bidirectional(layers.LSTM(128, return_sequences=False)),
            layers.Dropout(0.3),
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.2),
            layers.Dense(self.num_classes, activation="softmax"),
        ])
        model.compile(
            optimizer="adam",
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
        return model
