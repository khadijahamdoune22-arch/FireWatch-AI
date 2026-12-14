
from flask import Flask, render_template, request
from werkzeug.utils import secure_filename
from ultralytics import YOLO
import os
import cv2
import uuid

app = Flask(__name__)

app.config["UPLOAD_FOLDER"] = "static/uploads"
app.config["RESULT_FOLDER"] = "static/results"

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
os.makedirs(app.config["RESULT_FOLDER"], exist_ok=True)

MODEL_PATH = "best.pt"

model = None

if os.path.exists(MODEL_PATH):
    model = YOLO(MODEL_PATH)


@app.route("/", methods=["GET", "POST"])
def home():

    detections = []
    result_image = None
    error = None

    if request.method == "POST":

        if "image" not in request.files:
            error = "Aucune image sélectionnée."

        else:
            file = request.files["image"]

            if file.filename == "":
                error = "Veuillez choisir une image."

            elif not file.filename.lower().endswith(
                (".jpg", ".jpeg", ".png")
            ):
                error = "Format non accepté."

            elif model is None:
                error = "Le modèle YOLO best.pt n'est pas encore disponible."

            else:
                filename = secure_filename(file.filename)
                unique_name = str(uuid.uuid4()) + "_" + filename

                image_path = os.path.join(
                    app.config["UPLOAD_FOLDER"],
                    unique_name
                )

                file.save(image_path)

                results = model.predict(
                    source=image_path,
                    conf=0.25,
                    verbose=False
                )

                result = results[0]

                for box in result.boxes:
                    class_id = int(box.cls[0])
                    confidence = float(box.conf[0])

                    detections.append({
                        "class": result.names[class_id],
                        "confidence": round(confidence * 100, 2)
                    })

                output_name = "result_" + unique_name
                output_path = os.path.join(
                    app.config["RESULT_FOLDER"],
                    output_name
                )

                annotated_image = result.plot()
                cv2.imwrite(output_path, annotated_image)

                result_image = output_name

    return render_template(
        "index.html",
        detections=detections,
        result_image=result_image,
        error=error,
        model_ready=(model is not None)
    )


if __name__ == "__main__":
    app.run(debug=True)
