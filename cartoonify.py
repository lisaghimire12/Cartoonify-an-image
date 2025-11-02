import streamlit as st
import tensorflow as tf
import cv2
import numpy as np
import os

# Load the model once at start
@st.cache_resource
def load_model():
    model_path = os.path.join("models", "White-box-Cartoonization")
    st.write("📦 Loading Cartoonify model...")
    model = tf.saved_model.load(model_path)
    st.success("✅ Model loaded successfully!")
    return model

model = load_model()

# Cartoonify function
def cartoonify_image(input_path, output_path):
    # Read and preprocess image
    image = cv2.imread(input_path)
    if image is None:
        raise ValueError(f"❌ Image not found! Make sure {input_path} exists.")

    input_image = cv2.resize(image, (256, 256))
    input_image = input_image.astype(np.float32) / 255.0
    input_image = np.expand_dims(input_image, axis=0)

    # Run model inference
    infer = model.signatures['serving_default']
    output = infer(tf.constant(input_image))
    output_key = list(output.keys())[0]
    cartoon = output[output_key].numpy()[0]

    # Post-process and save
    cartoon = np.clip(cartoon, 0, 1)
    cartoon = (cartoon * 255).astype(np.uint8)
    cv2.imwrite(output_path, cv2.cvtColor(cartoon, cv2.COLOR_RGB2BGR))
    return output_path


# Streamlit Web Interface
st.set_page_config(page_title="🎨 Cartoonify App", page_icon="🎭")

st.title("🎨 Cartoonify Your Image!")
st.write("Upload a photo and see it transformed into a cartoon using AI 🤖")

uploaded_file = st.file_uploader("📂 Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    input_path = os.path.join("uploads", uploaded_file.name)
    os.makedirs("uploads", exist_ok=True)

    with open(input_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.image(input_path, caption="Original Image", use_column_width=True)

    if st.button("✨ Cartoonify"):
        output_path = os.path.join("outputs", "cartoonified_output.jpg")
        os.makedirs("outputs", exist_ok=True)

        with st.spinner("Cartoonifying... please wait ⏳"):
            cartoon_path = cartoonify_image(input_path, output_path)

        st.success("Done!")
        st.image(cartoon_path, caption="Cartoonified Image", use_column_width=True)
