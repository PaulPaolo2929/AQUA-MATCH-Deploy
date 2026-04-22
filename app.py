from flask import Flask, render_template, request
from ultralytics import YOLO
import os

app = Flask(__name__)

# CONFIGURATION
# Ensure this folder name matches your actual training folder (e.g., train-9)
MODEL_PATH = "runs/classify/train-9/weights/best.pt" 
UPLOAD_FOLDER = "static"

# Load the model
model = YOLO(MODEL_PATH) 

@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return "No image uploaded", 400

    file = request.files["image"]
    if file.filename == "":
        return "No selected file", 400

    # Save the uploaded file
    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filepath)

    # 1. Perform Inference
    results = model(filepath)

    # 2. Save the result back to static folder
    results[0].save(filename=filepath)

    # 3. Get the detected class
    class_id = results[0].probs.top1
    detected_fish = model.names[class_id]

    # 4. AQUA-MATCH Habitat Suitability Logic
    habitat_guide = {
        "Tilapia": "Highly Suitable: Primary species for Sampaloc Lake aquaculture.",
        "Catfish": "Suitable: Thrives in local fish ponds and lake edges.",
        "Big Head Carp": "Suitable: Commonly raised in Laguna's open-water pens.",
        "Snakehead": "Native: Adaptable to turbid lake environments.",
        "Goby": "Native: Key indicator of local freshwater biodiversity."
    }
    
    advice = habitat_guide.get(detected_fish, "Species not native to the Seven Lakes.")

    return render_template("index.html", 
                           image=file.filename, 
                           fish=detected_fish, 
                           advice=advice)

if __name__ == "__main__":
    app.run(debug=True)