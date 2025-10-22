import streamlit as st
from PIL import Image
from ultralytics import YOLO
import os

# ==============================
# APP TITLE & DESCRIPTION
# ==============================
st.title("♻️ Waste Classification & Decomposition Predictor")
st.write("""
Upload an image of waste, and this app will:
1. Classify it into one of 9 categories  
2. Tell you if it's **biodegradable or non-biodegradable**  
3. Estimate **how long it takes to decompose**

Powered by **YOLOv8** and **Streamlit** 🌍
""")

# ==============================
# MODEL LOADING
# ==============================
@st.cache_resource
def load_model():
    return YOLO("best.pt")  # Ensure best.pt is in the same directory

if not os.path.exists("best.pt"):
    st.error("❌ Model file 'best.pt' not found! Please place it in this folder.")
    st.stop()

model = load_model()

# ==============================
# DECOMPOSITION DATA
# ==============================
decomposition_info = {
    "Biodegradable": {"type": "Biodegradable", "days": "2–30 days"},
    "Cardboard": {"type": "Biodegradable", "days": "60–180 days"},
    "Glass": {"type": "Non-biodegradable", "days": "1,000,000+ years"},
    "Gloves": {"type": "Non-biodegradable", "days": "100–200 years"},
    "Masks": {"type": "Non-biodegradable", "days": "450 years"},
    "Medicines": {"type": "Non-biodegradable", "days": "Indefinite (chemical pollution)"},
    "Metal": {"type": "Non-biodegradable", "days": "50–500 years"},
    "Paper": {"type": "Biodegradable", "days": "2–6 weeks"},
    "Plastic": {"type": "Non-biodegradable", "days": "500–1000 years"},
}

# ==============================
# IMAGE UPLOADER
# ==============================
uploaded_file = st.file_uploader("📤 Upload a waste image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display uploaded image
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    # ==============================
    # PREDICTION
    # ==============================
    with st.spinner("🔍 Classifying..."):
        results = model.predict(image)
        class_index = results[0].probs.top1
        confidence = results[0].probs.top1conf.item()

    class_labels = [
        "Biodegradable", "Cardboard", "Glass", "Gloves", "Masks",
        "Medicines", "Metal", "Paper", "Plastic"
    ]
    predicted_class = class_labels[class_index]

    # ==============================
    # GET DECOMPOSITION DETAILS
    # ==============================
    info = decomposition_info[predicted_class]
    biodegradable_status = info["type"]
    decompose_time = info["days"]

    # ==============================
    # DISPLAY RESULTS
    # ==============================
    st.success(f"### 🧾 Predicted Category: **{predicted_class}**")
    st.write(f"**Confidence:** {confidence:.2f}")
    st.write(f"**Type:** {biodegradable_status}")
    st.write(f"**Estimated Decomposition Time:** {decompose_time}")

    # Add emoji for better UI
    if biodegradable_status == "Biodegradable":
        st.info("🌱 This material is biodegradable and decomposes naturally!")
    else:
        st.warning("🚫 This material is non-biodegradable and harmful to the environment!")

st.write("---")
st.caption("Developed using **YOLOv8** and **Streamlit** — promoting recycling and sustainability 🌏")
