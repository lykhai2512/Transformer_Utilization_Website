"""
Flask Web App for ViHSD Inference
REST API + HTML frontend for hate speech detection

Run: python app_flask.py
Then open: http://localhost:5000
"""

import torch
import sys
from pathlib import Path
from flask import Flask, render_template, request, jsonify
from functools import lru_cache

# Add src to path
sys.path.insert(0, str(Path.cwd() / 'src'))

from models.PhoBERT import PhoBERTClassifier
from models.tokenizer import load_tokenizer
from preprocess.preprocess import preprocess_text, load_teencode_dictionary


# ============================================================
# FLASK APP
# ============================================================

app = Flask(__name__, template_folder='templates', static_folder='static')

app.config['JSON_AS_ASCII'] = False  # Support Vietnamese characters

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL = None
TOKENIZER = None
TEENCODE_DICT = None

LABEL_NAMES = {
    0: "CLEAN",
    1: "OFFENSIVE",
    2: "HATE",
}

LABEL_EMOJIS = {
    "CLEAN": "🟢",
    "OFFENSIVE": "🟡",
    "HATE": "🔴",
}


# ============================================================
# LOAD MODEL
# ============================================================

def load_model():
    """Load model from checkpoint."""
    global MODEL, TOKENIZER, TEENCODE_DICT
    
    if MODEL is not None:
        return  # Already loaded
    
    print("[INFO] Loading model...")
    
    # Load model
    MODEL = PhoBERTClassifier(
        model_name="vinai/phobert-base",
        num_labels=3,
        dropout=0.1,
    )
    
    # Load checkpoint
    checkpoint_path = Path("weight/best.pth")
    
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Model not found: {checkpoint_path}")
    
    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False,
    )
    
    MODEL.load_state_dict(checkpoint["model_state_dict"])
    MODEL.to(DEVICE)
    MODEL.eval()
    
    # Load tokenizer
    TOKENIZER = load_tokenizer("vinai/phobert-base")
    
    # Load teencode dictionary
    TEENCODE_DICT = load_teencode_dictionary("data/teencode.json")
    
    print("[INFO] Model loaded successfully!")


# ============================================================
# INFERENCE
# ============================================================

@torch.no_grad()
def predict(text: str):
    """
    Predict label for input text.
    
    Returns:
        {
            "label_id": int,
            "label": str,
            "emoji": str,
            "confidence": float,
            "probabilities": {label: probability},
            "preprocessed_text": str
        }
    """
    
    # Preprocess
    preprocessed = preprocess_text(text, TEENCODE_DICT)
    
    # Tokenize
    encoded = TOKENIZER(
        preprocessed,
        max_length=128,
        truncation=True,
        padding="max_length",
        return_tensors="pt",
    )
    
    # Move to device
    input_ids = encoded["input_ids"].to(DEVICE)
    attention_mask = encoded["attention_mask"].to(DEVICE)
    
    # Forward pass
    logits = MODEL(
        input_ids=input_ids,
        attention_mask=attention_mask,
    )
    
    # Get prediction
    probabilities = torch.softmax(logits, dim=-1)
    label_id = torch.argmax(logits, dim=-1).item()
    confidence = probabilities[0, label_id].item()
    
    label_name = LABEL_NAMES[label_id]
    
    return {
        "label_id": label_id,
        "label": label_name,
        "emoji": LABEL_EMOJIS[label_name],
        "confidence": float(confidence),
        "probabilities": {
            LABEL_NAMES[i]: float(probabilities[0, i].item())
            for i in range(3)
        },
        "preprocessed_text": preprocessed,
    }


# ============================================================
# ROUTES
# ============================================================

@app.route("/")
def home():
    """Render home page."""
    return render_template("index.html")


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """
    API endpoint for prediction.
    
    Request JSON:
        {"text": "input text"}
    
    Response JSON:
        {
            "success": bool,
            "result": prediction result or error message
        }
    """
    
    try:
        data = request.get_json()
        
        if not data or "text" not in data:
            return jsonify({
                "success": False,
                "error": "No text provided",
            }), 400
        
        text = data["text"].strip()
        
        if not text:
            return jsonify({
                "success": False,
                "error": "Text cannot be empty",
            }), 400
        
        # Predict
        result = predict(text)
        
        return jsonify({
            "success": True,
            "result": result,
        })
    
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e),
        }), 500


@app.route("/api/info")
def api_info():
    """Get model information."""
    return jsonify({
        "model": "PhoBERT-base",
        "labels": LABEL_NAMES,
        "device": str(DEVICE),
        "classes": [
            {
                "id": 0,
                "name": "CLEAN",
                "emoji": "🟢",
                "description": "Non-offensive content",
            },
            {
                "id": 1,
                "name": "OFFENSIVE",
                "emoji": "🟡",
                "description": "Offensive language",
            },
            {
                "id": 2,
                "name": "HATE",
                "emoji": "🔴",
                "description": "Hate speech",
            },
        ],
    })


@app.route("/health")
def health():
    """Health check."""
    return jsonify({"status": "ok"})


# ============================================================
# ERROR HANDLERS
# ============================================================

@app.errorhandler(404)
def not_found(error):
    return jsonify({"error": "Not found"}), 404


@app.errorhandler(500)
def internal_error(error):
    return jsonify({"error": "Internal server error"}), 500


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    
    # Load model before starting server
    load_model()
    
    print()
    print("=" * 80)
    print("FLASK APP STARTING")
    print("=" * 80)
    print(f"Device: {DEVICE}")
    print(f"Model: PhoBERT-base")
    print(f"URL: http://localhost:5000")
    print("=" * 80)
    print()
    
    # Run server
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True,
        use_reloader=False,  # Disable reloader to avoid loading model twice
    )
