from flask import Flask, render_template, request
import numpy as np
import os
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

app = Flask(__name__)

# Load trained model
model = load_model("plant_disease_model.h5")

# Class labels
class_labels = [
'Pepper__bell___Bacterial_spot','Pepper__bell___healthy',
'Potato___Early_blight','Potato___Late_blight','Potato___healthy',
'Tomato_Bacterial_spot','Tomato_Early_blight','Tomato_Late_blight',
'Tomato_Leaf_Mold','Tomato_Septoria_leaf_spot',
'Tomato_Spider_mites_Two_spotted_spider_mite',
'Tomato__Target_Spot','Tomato__Tomato_YellowLeaf__Curl_Virus',
'Tomato__Tomato_mosaic_virus','Tomato_healthy'
]

# Upload folder
UPLOAD_FOLDER = "uploads"

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER


@app.route("/", methods=["GET","POST"])
def home():

    result = None
    img_path = None

    if request.method == "POST":

        file = request.files["file"]

        if file.filename != "":

            filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(filepath)

            img = image.load_img(filepath, target_size=(224,224))
            img_array = image.img_to_array(img)
            img_array = img_array / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            pred = model.predict(img_array)

            index = np.argmax(pred)
            confidence = np.max(pred) * 100

            disease = class_labels[index].replace("_"," ")

            if confidence >= 90:
                severity = "Severe"
            elif confidence >= 75:
                severity = "Moderate"
            else:
                severity = "Mild"

            result = {
                "disease": disease,
                "confidence": f"{confidence:.2f}%",
                "severity": severity
            }

            img_path = filepath

    return render_template("index.html", result=result, img_path=img_path)


if __name__ == "__main__":
    app.run(debug=True)