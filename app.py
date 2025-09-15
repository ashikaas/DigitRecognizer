import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from streamlit_drawable_canvas import st_canvas
from PIL import Image

st.title("🖌️ MNIST Digit Recognizer (Canvas)")

MODEL_PATH = "mnist_cnn.keras"

# Load model
model = load_model(MODEL_PATH)
st.success("Loaded pre-trained MNIST model!")

# Canvas for drawing
canvas_result = st_canvas(
    fill_color="#000000",
    stroke_width=15,
    stroke_color="#FFFFFF",
    background_color="#000000",
    height=280,
    width=280,
    drawing_mode="freedraw",
    key="canvas",
)

# Predict digit
if canvas_result.image_data is not None:
    img = Image.fromarray(canvas_result.image_data.astype('uint8')).convert("L")
    img = img.resize((28,28))
    img_array = np.array(img)/255.0
    if np.mean(img_array) > 0.5:
        img_array = 1 - img_array
    img_array = img_array.reshape(1,28,28,1)
    
    if st.button("Predict Digit"):
        prediction = np.argmax(model.predict(img_array))
        st.success(f"Predicted Digit: {prediction}")
        st.image(img, caption="Processed Digit", width=100)

