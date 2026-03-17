import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image

# ---------------------------------
# Load Fine-Tuned ResNet-50 Model
# ---------------------------------
model = load_model("pneumonia_resnet50_finetuned.h5")

st.set_page_config(
    page_title="Pneumonia Detection System",
    layout="centered"
)

st.title("🩺 Pneumonia Detection System")
st.write("Upload a chest X-ray image to predict **Pneumonia** or **Normal**")

uploaded_file = st.file_uploader(
    "Upload Chest X-ray Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="Uploaded Chest X-ray", use_column_width=True)

    # ---------------------------------
    # Preprocessing (MUST match training)
    # ---------------------------------
    img = img.resize((224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0

    # ---------------------------------
    # Prediction
    # ---------------------------------
    prediction = model.predict(img_array)[0][0]

    st.subheader("🧠 Model Prediction")

    if prediction > 0.5:
        st.error(f"🩺 **PNEUMONIA DETECTED**  \nConfidence: {prediction:.2f}")
    else:
        st.success(f"🫁 **NORMAL CHEST X-RAY**  \nConfidence: {1 - prediction:.2f}")
