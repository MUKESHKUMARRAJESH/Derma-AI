# main.py (Fixed + ABCDE analysis + proper predict response)
import tensorflow as tf
import numpy as np
from PIL import Image, UnidentifiedImageError
import io
import os
import logging
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import cv2

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

app = Flask(__name__, static_folder=".")
CORS(app)

# limit uploads to 16 MB
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

# --- Global Variables / Metadata ---
model_efficientnet = None
model_mobilenet = None
CLASS_NAMES = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
CLASS_INFO = {
    'akiec': ('Actinic Keratosis', 'A pre-cancerous skin lesion that can develop into squamous cell carcinoma if left untreated.'),
    'bcc': ('Basal Cell Carcinoma', 'The most common form of skin cancer. It is slow-growing and treatable when caught early.'),
    'bkl': ('Benign Keratosis-like Lesion', 'A common, non-cancerous skin growth that often appears in older adults.'),
    'df': ('Dermatofibroma', 'A common, benign skin nodule. It is harmless.'),
    'mel': ('Melanoma', 'A serious and aggressive form of skin cancer. Early detection is critical.'),
    'nv': ('Melanocytic Nevus', 'A common mole. The vast majority are benign, but some can develop into melanoma.'),
    'vasc': ('Vascular Lesion', 'A benign lesion formed by blood vessels, such as an angioma.')
}

def load_models():
    """Attempt to load both models. Return True if loaded, False otherwise."""
    global model_efficientnet, model_mobilenet
    try:
        effnet_path = 'derm_ai_model_90plus.keras'
        model_efficientnet = tf.keras.models.load_model(effnet_path)
        model_efficientnet.predict(np.zeros((1, 300, 300, 3)))
        logging.info(f"--- EfficientNet model loaded from {effnet_path} ---")

        mobilenet_path = 'mobilenet_model_best.keras'
        model_mobilenet = tf.keras.models.load_model(mobilenet_path)
        model_mobilenet.predict(np.zeros((1, 224, 224, 3)))
        logging.info(f"--- MobileNet model loaded from {mobilenet_path} ---")

        return True
    except Exception as e:
        logging.error(f"Failed to load models: {e}", exc_info=True)
        return False

def preprocess_image(input_data, img_size: int):
    """
    Accepts bytes or a file-like object or PIL.Image and returns a batched numpy array
    normalized for model input.
    """
    try:
        # Accept raw bytes
        if isinstance(input_data, (bytes, bytearray)):
            image = Image.open(io.BytesIO(input_data)).convert('RGB')
        # Accept file-like (BytesIO)
        elif hasattr(input_data, 'read'):
            image = Image.open(input_data).convert('RGB')
        # Accept PIL Image
        elif isinstance(input_data, Image.Image):
            image = input_data.convert('RGB')
        else:
            raise ValueError("Unsupported image input type for preprocessing.")

        image = image.resize((img_size, img_size))
        image_array = tf.keras.preprocessing.image.img_to_array(image)
        image_array = image_array / 255.0
        image_array = np.expand_dims(image_array, axis=0).astype(np.float32)
        return image_array
    except UnidentifiedImageError:
        raise ValueError("Invalid image file: could not identify image type.")
    except Exception as e:
        raise ValueError(f"Image preprocessing failed: {e}")

def analyze_abcde(image_bytes: bytes):
    """Basic ABCDE analysis prototype using OpenCV color-thresholding and contour metrics."""
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        open_cv_image = np.array(image)[:, :, ::-1].copy()  # RGB -> BGR

        # Convert to HSV and threshold for brownish/pigmented regions (prototype heuristic)
        hsv = cv2.cvtColor(open_cv_image, cv2.COLOR_BGR2HSV)
        lower_brown = np.array([5, 40, 20])
        upper_brown = np.array([30, 255, 255])
        mask = cv2.inRange(hsv, lower_brown, upper_brown)

        # Clean mask a bit
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return {"error": "Could not detect a distinct lesion."}

        main_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(main_contour)
        if area <= 0:
            return {"error": "Detected contour area too small for analysis."}

        results = {}
        # A - Asymmetry (compare halves inside bounding rect)
        x, y, w, h = cv2.boundingRect(main_contour)
        roi = mask[y:y+h, x:x+w]
        half = int(w/2) if w >= 2 else 1
        left = roi[:, :half]
        right = roi[:, -half:]
        asymmetry_score = abs(int(cv2.countNonZero(left)) - int(cv2.countNonZero(right))) / float(area)
        results['asymmetry_score'] = float(asymmetry_score)
        results['asymmetry'] = "High" if asymmetry_score > 0.15 else "Low"

        # B - Border irregularity (circularity)
        perimeter = cv2.arcLength(main_contour, True)
        circularity = (4 * np.pi * area) / (perimeter ** 2) if perimeter > 0 else 0.0
        results['circularity'] = float(circularity)
        results['border'] = "Irregular" if circularity < 0.7 else "Regular"

        # C - Color variation (std dev across lesion pixels in BGR channels)
        color_pixels = open_cv_image[np.where(mask != 0)]
        if color_pixels.size == 0:
            results['color'] = "Unknown"
            results['color_stddev'] = None
        else:
            std_dev_color = float(np.std(color_pixels))
            results['color_stddev'] = std_dev_color
            results['color'] = "High Variation" if std_dev_color > 25 else "Low Variation"

        return results
    except Exception as e:
        logging.error(f"ABCDE analysis error: {e}", exc_info=True)
        return {"error": "ABCDE analysis could not be completed."}

@app.route("/")
def serve_index():
    return send_from_directory('.', 'index.html')

@app.route("/<path:path>")
def serve_static(path):
    if path and os.path.exists(path):
        return send_from_directory('.', path)
    else:
        return serve_index()

@app.route("/predict", methods=["POST"])
def predict():
    if model_efficientnet is None or model_mobilenet is None:
        return jsonify({"error": "Models not loaded - server not ready."}), 503

    try:
        file = request.files.get('file')
        if not file:
            return jsonify({"error": "No file part in the request."}), 400

        filename = file.filename or "uploaded_image"
        image_bytes = file.read()
        if not image_bytes:
            return jsonify({"error": "Uploaded file is empty."}), 400

        # Preprocess for both models. preprocess_image accepts bytes or file-like.
        img_for_eff = preprocess_image(image_bytes, 300)
        img_for_mob = preprocess_image(image_bytes, 224)

        # Get predictions
        pred_eff = model_efficientnet.predict(img_for_eff)  # shape (1, num_classes)
        pred_mob = model_mobilenet.predict(img_for_mob)

        # Weighted ensemble
        final_pred = (pred_eff * 0.7) + (pred_mob * 0.3)
        probs = final_pred[0].astype(float)  # to native float

        # Top-3 indices
        top_idxs = np.argsort(probs)[::-1][:3]
        results = []
        for idx in top_idxs:
            cls_key = CLASS_NAMES[idx]
            results.append({
                "predicted_class": cls_key,
                "display_name": CLASS_INFO.get(cls_key, (cls_key, ""))[0],
                "confidence": float(probs[idx]),
                "description": CLASS_INFO.get(cls_key, ("", ""))[1]
            })

        # ABCDE analysis
        abcde = analyze_abcde(image_bytes)

        response = {
            "results": results,
            "class_names": CLASS_NAMES,
            "class_probabilities": probs.tolist(),
            "abcde_results": abcde
        }

        logging.info(f"Prediction OK - top: {results[0]['predicted_class']} ({results[0]['confidence']:.3f})")
        return jsonify(response)
    except Exception as e:
        logging.error(f"Unexpected server error in /predict: {e}", exc_info=True)
        return jsonify({"error": "Unexpected server error."}), 500

if __name__ == "__main__":
    if load_models():
        # Use 0.0.0.0 only for dev/testing; in production use behind a real server
        app.run(host='0.0.0.0', port=5000, debug=False)
