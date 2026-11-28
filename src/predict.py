"""
predict.py - "Try it" prediction for new messages (no retraining)
Owner: Zainab Saeed Almaghaslah (2230006830)

Loads a model that was saved to models/ and predicts the banking intent of a new
customer message. Empty or invalid input returns a helpful message, not an error.
"""

import os

import joblib

MODELS_DIR = "models"
MODEL_FILES = {
    "tfidf": "tfidf_lr.joblib",   # saved by Amal   (src/method1_tfidf.py)
    "embed": "embed_lr.joblib",   # saved by Ibtisam (src/method2_embed.py)
}

_cache = {}


def load_model(key):
    """Load a saved model once and reuse it."""
    if key not in MODEL_FILES:
        raise ValueError(f"Unknown model '{key}'. Choose one of: {list(MODEL_FILES)}")
    if key not in _cache:
        path = os.path.join(MODELS_DIR, MODEL_FILES[key])
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} not found. Run the training section of the notebook once first.")
        _cache[key] = joblib.load(path)
    return _cache[key]


def predict_intent(text, model_key="embed", top_k=3):
    """
    Returns a dict: {"ok": bool, "message": str, "label": str or None, "top": [(label, prob), ...]}
    """
    if not isinstance(text, str) or not text.strip():
        return {"ok": False, "label": None, "top": [],
                "message": "Please type a customer message, for example: 'I lost my bank card.'"}
    text = text.strip()
    if not any(ch.isalpha() for ch in text):
        return {"ok": False, "label": None, "top": [],
                "message": "The message has no words. Please type a sentence in English."}

    model = load_model(model_key)
    label = model.predict([text])[0]
    top = []
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba([text])[0]
        order = probs.argsort()[::-1][:top_k]
        top = [(model.classes_[i], round(float(probs[i]), 3)) for i in order]
    return {"ok": True, "label": label, "top": top, "message": ""}


def show_prediction(text, model_key="embed"):
    """Readable output for the notebook."""
    result = predict_intent(text, model_key)
    if not result["ok"]:
        print("Input problem:", result["message"])
        return result
    print(f"Message   : {text.strip()}")
    print(f"Prediction: {result['label']}   (model: {model_key})")
    if result["top"]:
        print("Top 3     : " + ", ".join(f"{l} ({p:.0%})" for l, p in result["top"]))
    return result
