from flask import Flask, render_template, request
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
import logging

app = Flask(__name__)

try:
    model_name = "j-hartmann/emotion-english-distilroberta-base"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    emotion_pipeline = pipeline(
        "text-classification",
        model=model,
        tokenizer=tokenizer,
        return_all_scores=True
    )
except Exception as e:
    logging.exception("ERROR: Failed to load model. Check internet or cache.")
    emotion_pipeline = None


@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if emotion_pipeline is None:
        return render_template("index.html",
                               error="Model failed to load. Check internet and restart the app.")

    text = request.form.get("text", "").strip()
    if not text:
        return render_template("index.html", error="Please enter some text.")

    try:
        results = emotion_pipeline(text)[0]
    except Exception:
        logging.exception("Prediction failed.")
        return render_template("index.html", error="Prediction failed. Try again.")

    results = sorted(results, key=lambda x: x["score"], reverse=True)
    top = results[0]
    predicted_label = top["label"]
    predicted_score = round(float(top["score"]) * 100, 2)

    display_results = [
        {"label": r["label"], "score": round(float(r["score"]) * 100, 2)}
        for r in results
    ]

    return render_template(
        "index.html",
        text=text,
        predicted_label=predicted_label,
        predicted_score=predicted_score,
        display_results=display_results
    )


if __name__ == "__main__":

    app.run(host="127.0.0.1", port=5000, debug=True)
