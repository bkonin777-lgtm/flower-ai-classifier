# Flower AI Classifier 🌻

A sleek, interactive web application that uses deep learning to identify different species of flowers from uploaded images. 

## 🚀 Features
* **AI Core:** Utilizes a pre-trained **VGG16** convolutional neural network architecture via transfer learning.
* **Interactive UI:** Built entirely with **Streamlit** for a seamless user experience.
* **Data Visualization:** Displays real-time probability charts showing how confident the AI is with its prediction.

## 🛠️ Tech Stack
* **Python 3.12**
* **TensorFlow / Keras** (Model Training & Inference)
* **Streamlit** (Web Framework)
* **Pillow** (Image Processing)
* **NumPy** (Data Manipulation)

## 📦 How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/bkonin777-lgtm/flower-ai-classifier.git](https://github.com/bkonin777-lgtm/flower-ai-classifier.git)
   cd flower-ai-classifier

   Install the dependencies:
    Bash

    pip install -r requirements.txt

    Train the model:
    Bash

    python main.py

    Launch the web app:
    Bash

    python -m streamlit run app.py

🌸 Supported Flowers

The model is trained on the Google flower dataset and can classify:

    Daisies

    Dandelions

    Roses

    Sunflowers

    Tulips

