import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # Suppress TensorFlow warnings

import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import plotly.graph_objects as go
from lightkurve import search_lightcurvefile

# ------------------------------------------------------------
# ⚙️ Streamlit Page Config
# ------------------------------------------------------------
st.set_page_config(
    page_title="Exoplanet Classifier",
    page_icon="🪐",
    layout="wide"
)

# ------------------------------------------------------------
# 🎨 Styling
# ------------------------------------------------------------
st.markdown("""
    <style>
    .stApp {
        background: radial-gradient(circle at top left, #0a0f2c, #000);
        font-family: 'Poppins', sans-serif;
        color: #fafafa;
    }
    .big-title {
        font-size: 2.8rem;
        text-align: center;
        color: #6fffe9;
        margin-bottom: 0.5rem;
    }
    .sub-title {
        text-align: center;
        color: #ccc;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    .result-box {
        background: rgba(255,255,255,0.08);
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
        box-shadow: 0 0 15px rgba(111,255,233,0.3);
        transition: 0.3s;
    }
    .result-box:hover {
        box-shadow: 0 0 25px rgba(111,255,233,0.6);
    }
    </style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------
# 🧠 Load Model
# ------------------------------------------------------------
@st.cache_resource
def load_model():
    try:
        model = tf.keras.models.load_model("final_model_20251027_174849.keras", compile=True)
        st.success("✅ Model loaded successfully.")
        return model
    except Exception as e:
        st.error(f"❌ Failed to load model: {e}")
        return None

model = load_model()

# ------------------------------------------------------------
# ⚙️ Preprocess Light Curve
# ------------------------------------------------------------
def preprocess_lightcurve(df, target_len=2000):
    df = df.dropna()
    flux = df["flux"].to_numpy()

    flux = np.clip(flux, np.percentile(flux, 1), np.percentile(flux, 99))
    flux = (flux - np.mean(flux)) / (np.std(flux) + 1e-8)

    if len(flux) >= target_len:
        flux = flux[:target_len]
    else:
        flux = np.pad(flux, (0, target_len - len(flux)), 'edge')

    return flux.reshape(1, target_len, 1)

# ------------------------------------------------------------
# 📡 Fetch Kepler Light Curve
# ------------------------------------------------------------
def fetch_kepler_curve(kic_id):
    try:
        search_result = search_lightcurvefile(kic_id, mission='Kepler', cadence='long')
        if len(search_result) == 0:
            raise ValueError("No light curve found for this ID.")

        # Always flatten to handle single vs multiple matches
        lcf = search_result.flatten()[0].download()
        lc = lcf.PDCSAP_FLUX.remove_nans()
        df = pd.DataFrame({"time": lc.time.value, "flux": lc.flux.value})
        return df
    except Exception as e:
        raise RuntimeError(f"Kepler fetch failed: {e}")

# ------------------------------------------------------------
# 🎯 Grad-CAM
# ------------------------------------------------------------
def get_gradcam_heatmap(model, input_data, layer_name):
    grad_model = tf.keras.models.Model(
        [model.inputs],
        [model.get_layer(layer_name).output, model.output]
    )
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(input_data)
        class_idx = tf.argmax(predictions[0])
        loss = predictions[:, class_idx]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1))
    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_sum(tf.multiply(pooled_grads, conv_outputs), axis=-1)
    heatmap = np.maximum(heatmap, 0) / (np.max(heatmap) + 1e-8)
    return heatmap.numpy()

# ------------------------------------------------------------
# 🚀 UI
# ------------------------------------------------------------
st.markdown("<div class='big-title'>🌌 Exoplanet Light Curve Classifier</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-title'>Upload or fetch Kepler data — AI predicts Confirmed, Candidate, or False Positive planets.</div>", unsafe_allow_html=True)

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📂 Upload CSV")
    uploaded_file = st.file_uploader("Upload a light curve CSV (columns: time, flux)", type=["csv"])

with col2:
    st.subheader("📡 Fetch from Kepler")
    target_name = st.text_input("Enter Kepler Object ID (e.g. 11446443 or KIC_11446443)")
    fetch_btn = st.button("🔭 Fetch Light Curve")

    if fetch_btn and target_name:
        with st.spinner("Fetching from NASA Kepler archive..."):
            try:
                clean_name = target_name.replace("KIC", "").replace("_", "").strip()
                df = fetch_kepler_curve(int(clean_name))
                st.session_state["fetched_df"] = df
                st.success(f"✅ Retrieved {len(df)} points for KIC {clean_name}")
            except Exception as e:
                st.error(f"❌ Could not fetch data: {e}")

# ------------------------------------------------------------
# 📈 Plot + Prediction
# ------------------------------------------------------------
data_source = None
if uploaded_file:
    df = pd.read_csv(uploaded_file)
    data_source = "Uploaded CSV"
elif "fetched_df" in st.session_state:
    df = st.session_state["fetched_df"]
    data_source = "Fetched Kepler Data"

if data_source and model is not None:
    st.subheader(f"📊 Light Curve Preview ({data_source})")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["time"], y=df["flux"],
                             mode="lines",
                             line=dict(color="#6fffe9", width=1.5)))
    fig.update_layout(template="plotly_dark",
                      margin=dict(l=10, r=10, t=40, b=10),
                      height=400,
                      title="Light Curve (Flux vs Time)")
    st.plotly_chart(fig, use_container_width=True)

    flux_input = preprocess_lightcurve(df)
    with st.spinner("🧠 Running AI model..."):
        preds = model.predict(flux_input)
        predicted_class = np.argmax(preds)
        confidence = float(np.max(preds)) * 100

    # Dynamically handle 2 or 3 class outputs
    n_classes = preds.shape[1]
    if n_classes == 3:
        labels = ["Candidate", "Confirmed", "False Positive"]
    elif n_classes == 2:
        labels = ["Confirmed", "False Positive"]
    else:
        labels = [f"Class {i}" for i in range(n_classes)]

    label = labels[predicted_class]

    st.markdown(f"""
    <div class='result-box'>
        <h3>Prediction: <span style='color:#6fffe9'>{label}</span></h3>
        <p>Confidence: {confidence:.2f}%</p>
    </div>
    """, unsafe_allow_html=True)

    if st.toggle("🔧 Debug Mode (Show Raw Probabilities)"):
        st.write({labels[i]: float(preds[0][i]) for i in range(len(labels))})

    if st.toggle("🔬 Show Explanation (Grad-CAM)"):
        try:
            conv_layers = [l.name for l in model.layers if len(l.output_shape) == 3]
            target_layer = conv_layers[-1] if conv_layers else model.layers[-3].name
            heatmap = get_gradcam_heatmap(model, flux_input, layer_name=target_layer)
            heatmap = np.interp(heatmap, (heatmap.min(), heatmap.max()), (0, 1))

            fig_cam = go.Figure()
            fig_cam.add_trace(go.Scatter(y=flux_input[0, :, 0],
                                         mode="lines",
                                         line=dict(color="white", width=1),
                                         name="Flux"))
            fig_cam.add_trace(go.Scatter(y=heatmap * np.max(flux_input[0, :, 0]),
                                         mode="lines",
                                         line=dict(color="red", width=2),
                                         name="Grad-CAM"))
            fig_cam.update_layout(template="plotly_dark",
                                  title="Grad-CAM (Important Regions in Light Curve)")
            st.plotly_chart(fig_cam, use_container_width=True)
        except Exception as e:
            st.warning(f"⚠️ Grad-CAM failed: {e}")
else:
    st.info("👆 Upload or fetch a light curve to start analysis.")

st.markdown("<hr><center>🚀 Built with ❤️ using Streamlit, TensorFlow & Kepler Data</center>", unsafe_allow_html=True)
