from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import tensorflow as tf
import numpy as np
import cv2
import os
from preprocessing import quality_pipeline

app = Flask(__name__, static_folder="frontend")
CORS(app)

IMG_SIZE = 224
CLASSES = ["Cataract", "Diabetic Retinopathy", "Glaucoma", "Normal"]

# Load model once at startup
model = tf.keras.models.load_model("retinal_model.keras")
print("Model loaded successfully.")


@app.route("/")
def index():
    return send_from_directory("frontend", "index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    # Save temporarily
    temp_path = "temp_upload.jpg"
    file.save(temp_path)

    # Run quality pipeline
    img = quality_pipeline(temp_path)

    if img is None:
        os.remove(temp_path)
        return jsonify({"error": "Image rejected due to poor quality (too blurry or dark)"}), 422

    # Resize and normalize
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    # Predict
    prediction = model.predict(img)
    probabilities = prediction[0].tolist()
    predicted_index = int(np.argmax(prediction))
    predicted_class = CLASSES[predicted_index]
    confidence = float(probabilities[predicted_index]) * 100

    os.remove(temp_path)

    return jsonify({
        "predicted_class": predicted_class,
        "confidence": round(confidence, 2),
        "probabilities": {
            CLASSES[i]: round(probabilities[i] * 100, 2)
            for i in range(len(CLASSES))
        }
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)
