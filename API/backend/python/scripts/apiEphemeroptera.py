from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os
import tempfile
import traceback
from grad_cam import preprocesar_img, grad_cam, overlay_heatmap, grad_cam_main


app = Flask(__name__)
CORS(app)

MODEL_PATH = "../cnns/ResNet50_c5_color.h5"
model = load_model(MODEL_PATH)

CLASS_NAMES = ["Baetidae","Caenidae","Heptageniidae","Leptohyphidae","Leptophlebiidae"]

@app.route("/predict", methods=["POST"])
def predict():
    try:

        if 'file' not in request.files:
            return jsonify({"error": "No se envió ningún archivo"}), 400

        file = request.files['file']
        if file.filename == "":
            return jsonify({"error": "Archivo sin nombre"}), 400

        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp_file:
            file.save(tmp_file.name)
            tmp_path = tmp_file.name
            print("Archivo temporal guardado en:", tmp_path)

        img = image.load_img(tmp_path, target_size=(224, 224))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        
        _, predict, _ =grad_cam_main(img_path=tmp_path, model_path=MODEL_PATH)
        class_idx = np.argmax(predict, axis=1)[0]
        print("Valores de probabilidades\n", predict)
        prediction = CLASS_NAMES[class_idx]
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        
        lastFile = "./grad_cam_result.jpg"
        try:
            return send_file(lastFile, mimetype='image/jpeg')
        except:
            return jsonify({"error": "No se pudo enviar el archivo de imagen"}), 500
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=9090, debug=True)
