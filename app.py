import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.title("My Flower Classifier AI 🌻")
st.write("Upload a picture of a flower, and the AI will guess what it is!")


@st.cache_resource
def load_my_model():
    return tf.keras.models.load_model('my_flower_model.h5')


model = load_my_model()
class_names = ['Daisy', 'Dandelion', 'Rose', 'Sunflower', 'Tulip']

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption='Your Uploaded Image', use_column_width=True)
    st.write("Thinking...")

    # Preprocess the image
    image_resized = image.resize((150, 150))
    img_array = tf.keras.preprocessing.image.img_to_array(image_resized)
    img_batch = np.expand_dims(img_array, axis=0)

    # Make the prediction
    predictions = model.predict(img_batch)
    probabilities = predictions[0]
    winning_index = np.argmax(probabilities)

    st.subheader(f"Prediction: It's a {class_names[winning_index]}! ({probabilities[winning_index] * 100:.2f}% sure)")

    # Create the chart
    chart_data = {class_names[i]: probabilities[i] * 100 for i in range(len(class_names))}
    st.bar_chart(chart_data)