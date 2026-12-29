import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
import os

# Load saved model
model = tf.keras.models.load_model(r"F:\parkinson_classification\final_model.keras")

# Class labels — update these as needed
class_names = ['np', 'p']  # 0 = np (non-parkinson), 1 = p (parkinson)
def predict_image(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = tf.expand_dims(img_array, axis=0)  # Add batch dimension
    img_array = img_array / 255.0  # Normalize if you used Rescaling(1./255)

    prediction = model.predict(img_array)
    class_index = int(prediction[0][0] > 0.5)  # 0 or 1
    confidence = prediction[0][0] if class_index == 1 else 1 - prediction[0][0]

    print(f"Prediction: {class_names[class_index]} ({confidence:.2f} confidence)")

predict_image(r"F:\parkinson_classification\test_images\p\_MPR_Thick_Range1__019.png")
