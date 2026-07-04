import json
import os
from datetime import datetime
from typing import Dict, List

from flask import Flask, flash, jsonify, redirect, render_template, request, send_from_directory, url_for

from config import BASE_DIR, EMOTION_DISPLAY, METRICS_PATH
from database import HistoryDatabase
from predict import EmotionPredictor

app = Flask(__name__)
app.secret_key = "emotion-detection-secret"

predictor = EmotionPredictor()
db = HistoryDatabase()


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        text = (request.form.get("text") or "").strip()
        if not text:
            flash("Please enter some text before predicting.", "danger")
            return redirect(url_for("index"))

        try:
            result = predictor.predict(text)
            db.add_prediction(text, result["emotion"], result["confidence"])
            history = db.get_history()
            metrics = load_metrics()
            return render_template(
                "index.html",
                result=result,
                history=history[:5],
                metrics=metrics,
                word_count=len(text.split()),
                char_count=len(text),
            )
        except Exception as exc:
            flash(f"Prediction failed: {exc}", "danger")
            return redirect(url_for("index"))

    history = db.get_history()[:5]
    metrics = load_metrics()
    return render_template("index.html", result=None, history=history, metrics=metrics, word_count=0, char_count=0)


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/history")
def history_page():
    records = db.get_history()
    return render_template("history.html", history=records)


@app.route("/predict", methods=["POST"])
def predict_api():
    payload = request.get_json(silent=True) or {}
    text = (payload.get("text") or "").strip()
    if not text:
        return jsonify({"success": False, "error": "Text is required."}), 400

    try:
        result = predictor.predict(text)
        db.add_prediction(text, result["emotion"], result["confidence"])
        return jsonify({"success": True, "result": result})
    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 500


@app.route("/history", methods=["GET"])
def history_api():
    return jsonify({"success": True, "history": db.get_history()})


@app.route("/history", methods=["DELETE"])
def clear_history_api():
    db.clear_history()
    return jsonify({"success": True, "message": "Prediction history cleared."})


@app.route("/download/<path:filename>")
def download_file(filename: str):
    return send_from_directory(str(BASE_DIR / "static" / "images"), filename)


@app.context_processor
def inject_globals():
    return {"emotions": EMOTION_DISPLAY}


def load_metrics() -> Dict[str, object]:
    if not METRICS_PATH.exists():
        return {}
    with open(METRICS_PATH, "r", encoding="utf-8") as handler:
        return json.load(handler)


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
