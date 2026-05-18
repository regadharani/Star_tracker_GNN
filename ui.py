import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
import os
import sys

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

import config
from catalogue.hipparcos import load_catalogue
from modules.m5_triangle_match import load_triangle_database
from modules.m1_image_input import load_fits_image
from modules.m2_preprocessing import preprocess_image
from modules.m3_star_detection import detect_stars
from modules.m4_pixel_to_vector import convert_pixels_to_vectors
from modules.m5_triangle_match import match_stars
from modules.m6_gnn_match import match_stars_gnn
from modules.m7_quest import quest_from_matches
from modules.m9_output import format_output
from synthetic.image_generator import generate_synthetic_image, save_synthetic_image
from camera.camera_model import StarTrackerCamera

# Set page layout
st.set_page_config(page_title="Star Tracker - Visual Debugger", page_icon="🌟", layout="wide")

# Dark theme styling for matplotlib
plt.style.use('dark_background')

@st.cache_resource
def load_data():
    catalogue = load_catalogue(config.CATALOGUE_FILE)
    tri_db = load_triangle_database(config.TRIANGLE_DB_FILE)
    return catalogue, tri_db

def main():
    # Sidebar
    st.sidebar.markdown("## 🌟 Star Tracker")
    st.sidebar.markdown("*Visual Pipeline Debugger*")
    st.sidebar.markdown("---")
    
    image_source = st.sidebar.selectbox(
        "Image Source",
        ["Demo — Orion (synthetic)", "Generate New Synthetic", "Upload Local FITS"]
    )
    
    uploaded_file = None
    if image_source == "Upload Local FITS":
        uploaded_file = st.sidebar.file_uploader("Upload FITS file", type=["fits", "fit", "fz"])
    
    st.sidebar.markdown("### ⚙️ Pipeline Settings")
    method = st.sidebar.selectbox("Matching Method", ["Triangle Matching", "GNN"])
    method_key = 'triangle' if method == "Triangle Matching" else 'gnn'
    
    fov = st.sidebar.slider("FOV (°)", 5.0, 40.0, 20.0, 0.1)
    mag_limit = st.sidebar.slider("Mag limit", 4.0, 8.5, 6.5, 0.1)
    angle_tolerance = st.sidebar.slider("Angle tolerance (°)", 0.001, 0.050, 0.010, 0.001)
    
    # Update config dynamically based on UI
    config.TRIANGLE_ANGLE_TOLERANCE_DEG = angle_tolerance
    config.HIPPARCOS_MAG_LIMIT = mag_limit
    
    # Main Header
    st.title("🌟 Star Tracker — Visual Debugger")
    
    try:
        catalogue, tri_db = load_data()
    except Exception as e:
        st.error(f"Failed to load data: {e}. Please run `python setup_data.py` first.")
        return
        
    camera = StarTrackerCamera(focal_length=config.SENSOR_WIDTH_PX / (2 * np.tan(np.radians(fov / 2))))
    
    import uuid
    if 'session_id' not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())
        
    # 1. Generate or load image
    demo_path = os.path.join(config.DATA_DIR, f"demo_image_{st.session_state.session_id}.fits")
    
    if image_source == "Upload Local FITS":
        if uploaded_file is not None:
            demo_path = os.path.join(config.DATA_DIR, f"uploaded_{st.session_state.session_id}.fits")
            with open(demo_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
        else:
            st.info("Please upload a FITS file in the sidebar to begin.")
            return
    else:
        # If generate new is selected or demo image doesn't exist, we recreate it
        if image_source == "Generate New Synthetic" or not os.path.exists(demo_path):
            ra = np.random.uniform(0, 360) if image_source == "Generate New Synthetic" else 84.0
            dec = np.random.uniform(-90, 90) if image_source == "Generate New Synthetic" else -1.0
            roll = np.random.uniform(0, 360) if image_source == "Generate New Synthetic" else 0.0
            result = generate_synthetic_image(catalogue, ra_deg=ra, dec_deg=dec, roll_deg=roll)
            save_synthetic_image(result, demo_path)
        
    fits_image = load_fits_image(demo_path)
    img_data = fits_image.data
    
    # 2. Pipeline execution
    cleaned = preprocess_image(img_data)
    detected_stars = detect_stars(cleaned)
    
    n_detected = len(detected_stars)
    if n_detected < config.MIN_STARS_FOR_MATCH:
        st.error(f"Failed: Only {n_detected} stars detected.")
        return
        
    st.success(f"Normal Scenario — {n_detected} stars detected.")
    st.caption(f"No WCS in FITS — using default {fov}° FOV synthetic camera")
    
    star_vectors = convert_pixels_to_vectors(detected_stars, camera)
    
    with st.spinner("Processing pipeline..."):
        # Match
        matches = []
        success = False
        
        if method_key == 'triangle':
            try:
                matches, success = match_stars(star_vectors, tri_db, catalogue)
            except Exception as e:
                st.error(f"Triangle matching failed: {e}")
        else:
            try:
                matches, success = match_stars_gnn(star_vectors, catalogue)
            except Exception as e:
                st.error(f"GNN matching failed: {e}")
            
        n_matched = len(matches) if matches else 0
        
    # UI Columns
    col1, col2, col3 = st.columns([1, 1, 1])
    
    with col1:
        st.markdown(f"**📸 PANEL 1 — STAR DETECTION**")
        fig1, ax1 = plt.subplots(figsize=(6, 6))
        # Display image
        vmax = np.percentile(img_data, 99.5)
        ax1.imshow(img_data, cmap='inferno', origin='lower', vmin=0, vmax=vmax)
        # Plot detections
        u = [s.u for s in detected_stars]
        v = [s.v for s in detected_stars]
        ax1.scatter(u, v, facecolors='none', edgecolors='cyan', s=100, linewidth=1.5)
        for i, (ui, vi) in enumerate(zip(u, v)):
            ax1.annotate(f"Det#{i}", (ui+5, vi+5), color='cyan', fontsize=8)
        ax1.set_title(f"Detection ({n_detected} stars)", color='gray', fontsize=10)
        ax1.axis('off')
        st.pyplot(fig1)
        
    with col2:
        st.markdown(f"**🔗 PANEL 2 — STAR IDENTIFICATION**")
        fig2, ax2 = plt.subplots(figsize=(6, 6))
        ax2.imshow(img_data, cmap='inferno', origin='lower', vmin=0, vmax=vmax)
        
        if success and matches:
            u_m = [detected_stars[m.star_index].u for m in matches]
            v_m = [detected_stars[m.star_index].v for m in matches]
            ax2.scatter(u_m, v_m, facecolors='none', edgecolors='red', s=120, linewidth=1.5)
            for m in matches:
                u_i = detected_stars[m.star_index].u
                v_i = detected_stars[m.star_index].v
                ax2.annotate(f"HIP {m.hip_id}", (u_i+5, v_i+5), color='yellow', fontsize=8)
        ax2.set_title(f"Identification ({n_matched} matched)", color='gray', fontsize=10)
        ax2.axis('off')
        st.pyplot(fig2)
        
    with col3:
        st.markdown(f"**⚙️ PANEL 3 — ATTITUDE OUTPUT**")
        if success and matches:
            quest_result = quest_from_matches(star_vectors, matches, catalogue)
            attitude = format_output(quest_result, method=method_key)
            
            # Format to look like terminal
            terminal_text = f"""
★ STAR TRACKER — ATTITUDE OUTPUT
─────────────────────────────────────────────
 Method    : {method}
 Stars     : {n_matched}
 
 Quaternion (scalar-first):
 q0 = {attitude.quaternion[0]:+0.9f}
 q1 = {attitude.quaternion[1]:+0.9f}
 q2 = {attitude.quaternion[2]:+0.9f}
 q3 = {attitude.quaternion[3]:+0.9f}
 
 Euler Angles (ZYX):
 Roll  = {attitude.roll:+0.4f} °
 Pitch = {attitude.pitch:+0.4f} °
 Yaw   = {attitude.yaw:+0.4f} °
 
 Residual  = {attitude.residual_arcsec:.2f} arcsec
"""
            st.markdown(f"```text\n{terminal_text}\n```")
        else:
            st.error("Star identification failed. Try adjusting parameters or check if GNN model is trained.")

if __name__ == "__main__":
    main()
