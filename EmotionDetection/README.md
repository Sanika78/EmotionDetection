# Emotion Detection System

## Overview
This project provides a complete web application for detecting emotions in user-entered text using a Bidirectional LSTM (Bi-LSTM) deep learning model. It includes training, evaluation, prediction, prediction history, and a modern responsive Flask UI.

## Features
- Text preprocessing: lowercase, punctuation removal, URL cleanup, number cleanup, stopword removal, tokenization, lemmatization
- Bidirectional LSTM model with embedding layer, dropout, dense layer, and softmax output
- Training and evaluation metrics: accuracy, precision, recall, F1 score, confusion matrix, classification report
- Flask web app with home, history, and about pages
- SQLite prediction history storage
- REST API endpoints for prediction and history management

## Installation
1. Create and activate a virtual environment.
2. Install requirements:
   ```bash
   pip install -r requirements.txt
   ```
3. Download the Kaggle Emotion Dataset and save it as dataset/emotion_dataset.csv.

## Training
Run:
```bash
python train.py
```

## Running the app
Run:
```bash
python app.py
```
Then open http://127.0.0.1:5000.

## Folder Structure
- dataset/ - Input dataset
- models/ - Model artifacts
- saved_model/ - Trained Keras model
- tokenizer/ - Tokenizer and label files
- templates/ - Flask HTML templates
- static/ - CSS, JS, and generated images
- app.py - Flask web application
- train.py - Training pipeline
- predict.py - Prediction logic
- preprocess.py - Text preprocessing
- model.py - Bi-LSTM model definition
- database.py - SQLite history storage
- config.py - Central configuration

## Future Improvements
- Support more emotion classes
- Add deployment to cloud platforms
- Improve model accuracy with larger datasets

## License
This project is for educational and demonstration purposes.
