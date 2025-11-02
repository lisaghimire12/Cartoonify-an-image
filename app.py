import streamlit as st
import tensorflow as tf
import cv2
import numpy as np
import os

# Define cartoonify function
def cartoonify(input_path, output_path):
    model_path = os.path.join("models", "White-box-Cartoonization")
    model = tf.saved_model.load(model_path)

    image = cv2.imread(input_path)
    if image is None:
        raise ValueError(f"❌ Image not found at {input_path}")

    # Resize image to match model input
    input_image = cv2.resize(image, (256, 256))
    input_image = input_image.astype(np.float32) / 255.0
    input_image = np.expand_dims(input_image, axis=0)

    # Run inference
    infer = model.signatures['serving_default']
    output = infer(tf.constant(input_image))
    output_key = list(output.keys())[0]
    cartoon = output[output_key].numpy()[0]

    cartoon = (cartoon * 255).astype(np.uint8)
    cv2.imwrite(output_path, cv2.cvtColor(cartoon, cv2.COLOR_RGB2BGR))


# Streamlit UI
st.set_page_config(page_title="Cartoonify Your Image", page_icon="🎨")

st.title("🎨 Cartoonify Your Image")
st.write("Upload an image and see it transformed into a cartoon!")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Save uploaded image temporarily
    input_path = os.path.join("uploaded_image.jpg")
    output_path = os.path.join("cartoonified_output.jpg")

    with open(input_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    # Display original image
    st.image(input_path, caption="Original Image", use_container_width=True)

    # Cartoonify button
    if st.button("✨ Cartoonify!"):
        with st.spinner("Processing..."):
            cartoonify(input_path, output_path)

        st.success(" Done! Here's your cartoonified image:")
        st.image(output_path, caption="Cartoonified Output", use_container_width=True)
