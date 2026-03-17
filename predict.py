import tensorflow as tf
import numpy as np
import cv2
import os

# Load trained model
model = tf.keras.models.load_model("pneumonia_model.h5")

# Image settings
IMG_SIZE = 224
IMAGE_PATH = "test_image"

# Load image
image_name = os.listdir(IMAGE_PATH)[0]
image_path = os.path.join(IMAGE_PATH, image_name)

img = cv2.imread(image_path)
img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
img = img / 255.0
img = np.expand_dims(img, axis=0)

# Prediction
prediction = model.predict(img)[0][0]

if prediction > 0.5:
    print("🩺 Prediction: PNEUMONIA")
else:
    print("🫁 Prediction: NORMAL")
