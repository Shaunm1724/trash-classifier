import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np

# --- CONFIGURATION ---
WEIGHTS_PATH = 'models/trash_classifier_model.h5' # Make sure you are using the .h5 file
CLASS_NAMES = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']
IMG_SIZE = (224, 224)

# --- MODEL DEFINITION (THE CRUCIAL FIX) ---
def create_model():
    """
    This function defines the model architecture from scratch.
    This is the exact same architecture you used in Google Colab.
    """
    inputs = tf.keras.layers.Input(shape=(224, 224, 3))
    
    base_model = tf.keras.applications.EfficientNetB3(
        include_top=False,
        weights=None,  # We don't need pre-trained weights here, we will load our own
        input_tensor=inputs
    )
    
    # We don't need to freeze/unfreeze layers here, that's only for training
    
    x = base_model.output
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(len(CLASS_NAMES), activation='softmax')(x)
    
    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    return model

# --- MODEL LOADING ---
@st.cache_resource
def load_model_with_weights(weights_path):
    """
    Builds the model architecture and then loads the trained weights into it.
    This is the robust way to load a model.
    """
    try:
        # Step 1: Create the model architecture (an empty skeleton)
        model = create_model()
        # Step 2: Load the trained weights into the skeleton
        model.load_weights(weights_path)
        print("Model and weights loaded successfully.")
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        print(f"Error loading model: {e}")
        return None

model = load_model_with_weights(WEIGHTS_PATH)

# --- IMAGE PREPROCESSING (No changes needed here) ---
def preprocess_image(image_pil):
    """
    Preprocesses the PIL image to match the model's input requirements.
    """
    image_rgb = image_pil.convert("RGB")
    image_resized = image_rgb.resize(IMG_SIZE)
    image_array = np.array(image_resized)
    image_array = np.expand_dims(image_array, axis=0)
    return image_array

# --- STREAMLIT APP LAYOUT (No changes needed here) ---

st.set_page_config(page_title="Trash Classifier", page_icon="♻️")

st.title("Trash Classifier ♻️")
st.markdown(
    "Upload an image of a piece of trash, and the model will predict its category. "
    "On a mobile device, this will give you the option to take a photo directly."
)

uploaded_file = st.file_uploader(
    "Choose a trash image...",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption='Your Uploaded Image.', use_container_width=True)

    if st.button('Classify Image'):
        if model is not None:
            with st.spinner('Classifying...'):
                preprocessed_image = preprocess_image(image)
                prediction = model.predict(preprocessed_image)
                predicted_class_index = np.argmax(prediction)
                predicted_class_name = CLASS_NAMES[predicted_class_index]
                confidence_score = np.max(prediction) * 100

                st.success(f"Prediction: **{predicted_class_name.capitalize()}**")
                st.info(f"Confidence: **{confidence_score:.2f}%**")
        else:
            st.error("Model is not loaded. Please check the model file path.")

st.sidebar.title("About")
st.sidebar.info(
    "This is a web app built with Streamlit to classify trash into six categories. "
    "It uses a deep learning model (EfficientNet) trained on the TrashNet dataset."
)