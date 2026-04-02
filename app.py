import os
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from sketch_core import (
    compare_sketches,
    decode_data_url,
    encode_image,
    load_similarity_model,
)


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.getenv("SKETCH_MODEL_PATH", BASE_DIR / "models" / "sketch_siamese.keras"))

app = Flask(__name__)
similarity_model = load_similarity_model(MODEL_PATH)


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/health")
def health():
    return jsonify(
        {
            "status": "ok",
            "model_loaded": similarity_model is not None,
            "model_path": str(MODEL_PATH),
        }
    )


@app.post("/compare")
def compare():
    payload = request.get_json(silent=True) or {}
    reference_data = payload.get("reference")
    sketch_data = payload.get("image")
    if not reference_data or not sketch_data:
        return jsonify({"error": "Reference image and sketch image are both required."}), 400

    reference = decode_data_url(reference_data)
    sketch = decode_data_url(sketch_data)
    result = compare_sketches(reference, sketch, similarity_model=similarity_model)

    return jsonify(
        {
            "overlay": encode_image(result.overlay),
            "aligned": encode_image(result.aligned),
            "issues": result.issues,
            "issues_found": len(result.issues),
            "error_percent": result.error_percent,
            "structure_score": result.structure_score,
            "model_used": result.model_used,
        }
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
