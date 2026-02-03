import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# ---------------- CONFIG ----------------
MODEL_PATH = "DenseNet201.tflite"   # keep model in repo root

# 30 waste classes (same order as training)
classes = [
    'aerosol_cans', 'aluminum_food_cans', 'aluminum_soda_cans', 'cardboard_boxes',
    'cardboard_packaging', 'clothing', 'coffee_grounds', 'disposable_plastic_cutlery',
    'eggshells', 'food_waste', 'glass_beverage_bottles', 'glass_cosmetic_containers',
    'glass_food_jars', 'magazines', 'newspaper', 'office_paper', 'paper_cups',
    'plastic_cup_lids', 'plastic_detergent_bottles', 'plastic_food_containers',
    'plastic_shopping_bags', 'plastic_soda_bottles', 'plastic_straws',
    'plastic_trash_bags', 'plastic_water_bottles', 'shoes', 'steel_food_cans',
    'styrofoam_cups', 'styrofoam_food_containers', 'tea_bags'
]

# Waste category mapping
waste_info = {
    "Recyclable": [
        'aerosol_cans', 'aluminum_food_cans', 'aluminum_soda_cans',
        'cardboard_boxes', 'cardboard_packaging',
        'glass_beverage_bottles', 'glass_cosmetic_containers',
        'glass_food_jars', 'magazines', 'newspaper', 'office_paper',
        'plastic_cup_lids', 'plastic_detergent_bottles',
        'plastic_food_containers', 'plastic_soda_bottles',
        'plastic_water_bottles', 'steel_food_cans'
    ],
    "Burnable": [
        'clothing', 'disposable_plastic_cutlery', 'plastic_shopping_bags',
        'plastic_straws', 'plastic_trash_bags', 'shoes',
        'styrofoam_cups', 'styrofoam_food_containers'
    ],
    "Compostable": [
        'coffee_grounds', 'eggshells', 'food_waste',
        'tea_bags', 'paper_cups'
    ]
}

category_details = {
    "Recyclable": "This item can be recycled. Rinse and dry before recycling.",
    "Burnable": "This item is burnable. Consider reuse before disposal.",
    "Compostable": "This waste is compostable. Decomposes in 1–6 months.",
    "Landfill": "Dispose in landfill if no better option exists."
}

# ---------------- LOAD TFLITE MODEL ----------------
@st.cache_resource
def load_tflite():
    interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
    interpreter.allocate_tensors()
    return interpreter

interpreter = load_tflite()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# ---------------- UI ----------------
st.set_page_config(page_title="Smart Waste Classifier", layout="centered")
st.title("🗑️ Smart Waste Classifier")
st.write("Upload an image of waste and get disposal guidance.")

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

def preprocess_image(image):
    image = image.resize((224, 224))
    img = np.array(image) / 255.0
    img = img.astype(np.float32)
    return np.expand_dims(img, axis=0)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    st.write("🔍 Analyzing image...")

    input_tensor = preprocess_image(image)

    interpreter.set_tensor(input_details[0]['index'], input_tensor)
    interpreter.invoke()
    predictions = interpreter.get_tensor(output_details[0]['index'])

    pred_index = int(np.argmax(predictions))
    pred_class = classes[pred_index]
    confidence = float(predictions[0][pred_index]) * 100

    if pred_class in waste_info["Recyclable"]:
        category = "Recyclable"
    elif pred_class in waste_info["Burnable"]:
        category = "Burnable"
    elif pred_class in waste_info["Compostable"]:
        category = "Compostable"
    else:
        category = "Landfill"

    st.success(f"✅ Predicted: **{pred_class.replace('_', ' ').title()}**")
    st.info(f"📦 Category: **{category}**")
    st.write(f"🧠 Model Confidence: **{confidence:.2f}%**")

    st.markdown("---")
    st.subheader("♻️ Disposal Instructions")
    st.write(category_details[category])
