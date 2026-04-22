import cv2
import numpy as np
import tensorflow as tf
from preprocessing import quality_pipeline

IMG_SIZE = 224

# Load trained model
model = tf.keras.models.load_model("retinal_model.keras")

# Class labels (must match training order)
classes = ["Cataract", "DR", "Glaucoma", "Normal"]

# Image path
image_path = r"C:\Users\akash\OneDrive\Desktop\quality_retinopathy\dataset\Valid\2335_left.jpg"

# Apply quality-aware preprocessing
img = quality_pipeline(image_path)

if img is None:
    print("Image rejected due to poor quality")

else:
    
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))


    img = img / 255.0

    
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)

    predicted_class = classes[np.argmax(prediction)]

    print("Predicted Disease:", predicted_class)
    print("Prediction probabilities:", prediction)