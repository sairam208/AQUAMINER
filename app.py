"""
AquaMiner-Sense - Adaptive Multimodal Seabed Mineral Prospectivity Mapping
Smart India Hackathon (SIH 2026) Software Proof-of-Concept Prototype

DISCLAIMER: SIMULATED SENSOR DATA – SOFTWARE PROOF OF CONCEPT
"""

import os
import sys
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image

# Ensure src modules can be imported smoothly
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.data_generator import generate_synthetic_survey, save_synthetic_data, SPECTRAL_WAVELENGTHS
from src.vision_model import generate_procedural_seabed_image, extract_computer_vision_features
from src.spectral_model import extract_spectral_features, plot_spectral_signature_plotly
from src.magnetic_model import compute_magnetic_features, plot_magnetic_profile_plotly
from src.sensor_fusion import batch_fuse_survey_data, calculate_mps_and_confidence
from src.adaptive_rescan import perform_adaptive_rescan, rescan_high_priority_targets
from src.preprocessing import train_and_evaluate_rf_model
from src.mapping import create_prospectivity_map_plotly

# ==============================================================================
# STREAMLIT PAGE CONFIG & CUSTOM DARK OCEAN CSS STYLING
# ==============================================================================
st.set_page_config(
    page_title="AquaMiner-Sense | Seabed Mineral Prospectivity",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded"
)

CUSTOM_CSS = """
<style>
    /* Dark Ocean Sci-Fi Design System */
    .main {
        background-color: #0B1120;
        color: #F1F5F9;
        font-family: 'Inter', system-ui, -apple-system, sans-serif;
    }
    
    /* Top Header Status Banner */
    .top-status-bar {
        background: linear-gradient(90deg, #0F172A 0%, #1E293B 100%);
        border-bottom: 2px solid #00F2FE;
        padding: 0.8rem 1.5rem;
        border-radius: 8px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 1rem;
    }
    .status-badge {
        background-color: #064E3B;
        color: #34D399;
        font-weight: 600;
        font-size: 0.85rem;
        padding: 0.25rem 0.75rem;
        border-radius: 20px;
        border: 1px solid #10B981;
    }
    .sim-disclaimer-box {
        background: rgba(225, 29, 72, 0.15);
        border: 1px solid #F43F5E;
        color: #FECDD3;
        padding: 0.6rem 1rem;
        border-radius: 8px;
        font-weight: 700;
        text-align: center;
        letter-spacing: 0.05em;
        margin-bottom: 1.5rem;
    }
    
    /* Glassmorphism Metric Cards */
    .glass-card {
        background: rgba(30, 41, 59, 0.7);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1.2rem;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
        backdrop-filter: blur(10px);
        margin-bottom: 1rem;
    }
    .metric-value {
        font-size: 2.2rem;
        font-weight: 800;
        color: #00F2FE;
        line-height: 1.1;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        font-weight: 600;
    }
    
    /* Priority Badges */
    .priority-high {
        background-color: rgba(239, 68, 68, 0.2);
        color: #F87171;
        border: 1px solid #EF4444;
        padding: 0.3rem 0.8rem;
        border-radius: 6px;
        font-weight: 700;
    }
    .priority-med {
        background-color: rgba(245, 158, 11, 0.2);
        color: #FBBF24;
        border: 1px solid #F59E0B;
        padding: 0.3rem 0.8rem;
        border-radius: 6px;
        font-weight: 700;
    }
    .priority-low {
        background-color: rgba(16, 185, 129, 0.2);
        color: #34D399;
        border: 1px solid #10B981;
        padding: 0.3rem 0.8rem;
        border-radius: 6px;
        font-weight: 700;
    }
    
    /* Hide Streamlit default top padding */
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ==============================================================================
# STATE MANAGEMENT & INITIALIZATION
# ==============================================================================
@st.cache_data
def get_initial_survey_data(grid_size: int, seed: int):
    """Generate or retrieve cached survey data."""
    df_raw = generate_synthetic_survey(grid_size=grid_size, seed=seed)
    return df_raw


if "survey_seed" not in st.session_state:
    st.session_state["survey_seed"] = 42

if "selected_target_id" not in st.session_state:
    st.session_state["selected_target_id"] = "TARGET #07"  # Default highlight target

if "rescan_history" not in st.session_state:
    st.session_state["rescan_history"] = {}


# ==============================================================================
# SIDEBAR CONTROLS
# ==============================================================================
with st.sidebar:
    st.image("https://img.icons8.com/isometric-line/100/submarine.png", width=64)
    st.title("AquaMiner-Sense")
    st.caption("SIH 2026 Software Proof-of-Concept")
    st.markdown("---")
    
    st.subheader("⚙️ Survey Parameters")
    grid_size = st.slider("Grid Size (N × N)", min_value=10, max_value=30, value=20, step=5)
    
    st.markdown("---")
    st.subheader("⚖️ Sensor Fusion Weights (MPS)")
    w_visual = st.slider("Visual Weight", 0.0, 1.0, 0.35, 0.05)
    w_spectral = st.slider("Spectral Weight", 0.0, 1.0, 0.30, 0.05)
    w_magnetic = st.slider("Magnetic Weight", 0.0, 1.0, 0.20, 0.05)
    w_env = st.slider("Environmental Weight", 0.0, 1.0, 0.10, 0.05)
    w_spatial = st.slider("Spatial Weight", 0.0, 1.0, 0.05, 0.05)
    
    total_w = w_visual + w_spectral + w_magnetic + w_env + w_spatial
    if abs(total_w - 1.0) > 0.01:
        st.warning(f"Weights sum to {total_w:.2f} (auto-normalizing)")
        w_visual /= total_w
        w_spectral /= total_w
        w_magnetic /= total_w
        w_env /= total_w
        w_spatial /= total_w
        
    fusion_weights = {
        "visual": w_visual,
        "spectral": w_spectral,
        "magnetic": w_magnetic,
        "environmental": w_env,
        "spatial": w_spatial
    }
    
    st.markdown("---")
    st.subheader("🎯 Rescan Trigger Threshold")
    rescan_threshold = st.slider("MPS Threshold", 50, 90, 70)
    
    st.markdown("---")
    st.subheader("🎮 Quick Actions")
    if st.button("⚡ Generate New Survey Grid", use_container_width=True):
        st.session_state["survey_seed"] = np.random.randint(1, 10000)
        st.session_state["rescan_history"] = {}
        st.rerun()
        
    if st.button("🔄 Execute Full Adaptive Rescan", use_container_width=True):
        st.toast("Adaptive rescan initiated across all anomaly targets!")


# Load and Fuse Baseline Data
df_raw = get_initial_survey_data(grid_size, st.session_state["survey_seed"])
df_fused = batch_fuse_survey_data(df_raw, fusion_weights)

# Apply any previous session rescan history
for tid, rescan_dict in st.session_state["rescan_history"].items():
    idx_list = df_fused.index[df_fused["target_id"] == tid].tolist()
    if idx_list:
        idx = idx_list[0]
        for k, v in rescan_dict.items():
            if k in df_fused.columns:
                df_fused.at[idx, k] = v


# ==============================================================================
# MAIN DASHBOARD HEADER & STATUS BAR
# ==============================================================================
col_title, col_status = st.columns([3, 2])
with col_title:
    st.title("🌊 AquaMiner-Sense")
    st.markdown("### Adaptive Multimodal Seabed Mineral Prospectivity Mapping")

with col_status:
    st.markdown(
        """
        <div style="text-align: right; padding-top: 1rem;">
            <span class="status-badge">● SIMULATION MODE</span>
            <span class="status-badge" style="background:#0369A1; color:#38BDF8; border-color:#0284C7;">● SENSORS ONLINE</span>
            <span class="status-badge" style="background:#581C87; color:#C084FC; border-color:#7E22CE;">● AI ENGINE ONLINE</span>
        </div>
        """,
        unsafe_allow_html=True
    )

# Mandatory Software Proof-of-Concept Disclaimer
st.markdown(
    """
    <div class="sim-disclaimer-box">
        ⚠️ SIMULATED SENSOR DATA – SOFTWARE PROOF OF CONCEPT
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown("---")


# ==============================================================================
# SECTION 1: SURVEY OVERVIEW METRICS
# ==============================================================================
high_prio_cnt = len(df_fused[df_fused["priority"] == "HIGH"])
avg_conf = round(df_fused["confidence"].mean(), 1)
max_mps = round(df_fused["MPS"].max(), 1)
total_points = len(df_fused)

mcol1, mcol2, mcol3, mcol4 = st.columns(4)

with mcol1:
    st.markdown(
        f"""
        <div class="glass-card">
            <div class="metric-label">Total Survey Points</div>
            <div class="metric-value">{total_points}</div>
            <div style="color: #64748B; font-size: 0.8rem;">{grid_size} × {grid_size} Grid Cells</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with mcol2:
    st.markdown(
        f"""
        <div class="glass-card">
            <div class="metric-label">High-Priority Targets</div>
            <div class="metric-value" style="color: #F87171;">{high_prio_cnt}</div>
            <div style="color: #64748B; font-size: 0.8rem;">{round(high_prio_cnt/total_points*100, 1)}% of Grid Area</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with mcol3:
    st.markdown(
        f"""
        <div class="glass-card">
            <div class="metric-label">Average Confidence</div>
            <div class="metric-value" style="color: #34D399;">{avg_conf}%</div>
            <div style="color: #64748B; font-size: 0.8rem;">Multimodal Agreement</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with mcol4:
    st.markdown(
        f"""
        <div class="glass-card">
            <div class="metric-label">Peak Prospectivity</div>
            <div class="metric-value" style="color: #FBBF24;">{max_mps}</div>
            <div style="color: #64748B; font-size: 0.8rem;">Scale 0 – 100 MPS</div>
        </div>
        """,
        unsafe_allow_html=True
    )


# ==============================================================================
# SECTION 2: INTERACTIVE MAP & TARGET SELECTION
# ==============================================================================
st.subheader("🗺️ Seabed Prospectivity Heatmap")

col_map, col_select = st.columns([3, 1.2])

with col_select:
    st.markdown("#### 🎯 Select Survey Target")
    target_options = df_fused["target_id"].tolist()
    
    # Ensure default TARGET #07 is prioritized if present
    default_idx = target_options.index("TARGET #07") if "TARGET #07" in target_options else 0
    
    selected_target = st.selectbox(
        "Choose Location:",
        target_options,
        index=default_idx,
        key="target_selector"
    )
    st.session_state["selected_target_id"] = selected_target
    
    # Filter selected target row
    target_data = df_fused[df_fused["target_id"] == selected_target].iloc[0].to_dict()
    
    st.markdown(f"**Selected Target:** `{target_data['target_id']}`")
    st.markdown(f"**Location:** `X={target_data['x']}, Y={target_data['y']}`")
    st.markdown(f"**Depth:** `{target_data['depth_m']} m`")
    st.markdown(f"**Deposit Indication:** `{target_data['ground_truth_class']}`")
    
    if target_data["priority"] == "HIGH":
        st.markdown('<span class="priority-high">HIGH PRIORITY ANOMALY</span>', unsafe_allow_html=True)
    elif target_data["priority"] == "MEDIUM":
        st.markdown('<span class="priority-med">MEDIUM PRIORITY ANOMALY</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="priority-low">LOW PRIORITY SEDIMENT</span>', unsafe_allow_html=True)
        
    st.markdown("<br>", unsafe_allow_html=True)
    if target_data["is_rescanned"]:
        st.success("✅ Rescanned with High Integration Mode")
    else:
        st.info("ℹ️ Baseline Scout Measurements")

with col_map:
    fig_map = create_prospectivity_map_plotly(
        df_fused,
        selected_target_id=st.session_state["selected_target_id"],
        grid_size=grid_size
    )
    st.plotly_chart(fig_map, use_container_width=True)


# ==============================================================================
# SECTION 3: SELECTED TARGET DETAILS & SYNTHETIC SEABED IMAGE
# ==============================================================================
st.markdown("---")
st.subheader(f"🔍 Target Analysis: {target_data['target_id']}")

tcol_img, tcol_scores, tcol_rec = st.columns([1.2, 1.2, 1.6])

with tcol_img:
    st.markdown("##### 📷 Synthetic Seabed Camera View")
    
    # Generate procedural seabed image for current target
    seabed_img = generate_procedural_seabed_image(
        ground_truth_class=target_data["ground_truth_class"],
        visual_score=target_data["visual_score"],
        seed=st.session_state["survey_seed"] + target_data["x"] * 100 + target_data["y"]
    )
    
    # Extract Computer Vision features
    cv_features = extract_computer_vision_features(seabed_img)
    
    st.image(seabed_img, use_container_width=True, caption=f"Simulated RGB View ({target_data['ground_truth_class']})")
    st.caption(
        f"CV Features: {cv_features['detected_object_count']} objects detected | "
        f"{cv_features['area_coverage_pct']}% area coverage"
    )

with tcol_scores:
    st.markdown("##### 📊 Prospectivity & Confidence Gauges")
    
    mps_val = target_data["MPS"]
    conf_val = target_data["confidence"]
    
    fig_mps = go.Figure(go.Indicator(
        mode="gauge+number",
        value=mps_val,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "<b>Mineral Prospectivity Score</b>", 'font': {'size': 14, 'color': '#FFFFFF'}},
        gauge={
            'axis': {'range': [0, 100], 'tickcolor': "#FFFFFF"},
            'bar': {'color': "#00F2FE"},
            'steps': [
                {'range': [0, 50], 'color': "#1E293B"},
                {'range': [50, 75], 'color': "#334155"},
                {'range': [75, 100], 'color': "#475569"}
            ],
            'threshold': {'line': {'color': "#F43F5E", 'width': 4}, 'thickness': 0.75, 'value': 75}
        }
    ))
    fig_mps.update_layout(height=220, paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#E0E6ED"), margin=dict(l=20,r=20,t=40,b=20))
    st.plotly_chart(fig_mps, use_container_width=True)
    
    st.markdown(f"**Sensor Agreement:** `{target_data['sensor_agreement']}` | **Confidence:** `{conf_val}%`")

with tcol_rec:
    st.markdown("##### 📋 Exploration Recommendation Engine")
    st.info(f"**Recommendation:**\n\n{target_data['recommendation']}")
    
    st.markdown("##### ⚡ Adaptive Rescan Action")
    if st.button(f"🔄 Execute Adaptive Rescan on {target_data['target_id']}", use_container_width=True):
        rescanned_dict, delta = perform_adaptive_rescan(target_data, fusion_weights)
        st.session_state["rescan_history"][target_data["target_id"]] = rescanned_dict
        st.success(f"Rescan completed for {target_data['target_id']}!")
        st.rerun()


# ==============================================================================
# SECTION 4: MULTIMODAL SENSOR EVIDENCE CARDS
# ==============================================================================
st.markdown("---")
st.subheader("📡 Multimodal Sensor Evidence Breakdown")

ecol1, ecol2, ecol3, ecol4 = st.columns(4)

with ecol1:
    st.markdown(
        f"""
        <div class="glass-card">
            <h4>📷 Visual Sensor</h4>
            <div class="metric-value">{target_data['visual_score']:.2f}</div>
            <p style="color:#94A3B8; font-size:0.85rem; margin-top:0.5rem;">
                <b>Detected Objects:</b> {cv_features['detected_object_count']}<br>
                <b>Area Coverage:</b> {cv_features['area_coverage_pct']}%<br>
                <b>Texture Contrast:</b> {cv_features['texture_contrast_std']}
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

with ecol2:
    spec_feats = extract_spectral_features(target_data)
    st.markdown(
        f"""
        <div class="glass-card">
            <h4>🌈 Spectral (8-Band)</h4>
            <div class="metric-value" style="color:#38BDF8;">{target_data['spectral_score']:.2f}</div>
            <p style="color:#94A3B8; font-size:0.85rem; margin-top:0.5rem;">
                <b>NIR/Blue Ratio:</b> {spec_feats['nir_blue_ratio']}<br>
                <b>Red/Green Ratio:</b> {spec_feats['red_green_ratio']}<br>
                <b>REE Abs (570nm):</b> {spec_feats['ree_absorption_570']}
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

with ecol3:
    mag_feats = compute_magnetic_features(target_data)
    st.markdown(
        f"""
        <div class="glass-card">
            <h4>🧲 Magnetometer</h4>
            <div class="metric-value" style="color:#F43F5E;">{target_data['magnetic_score']:.2f}</div>
            <p style="color:#94A3B8; font-size:0.85rem; margin-top:0.5rem;">
                <b>Measured Field:</b> {mag_feats['measured_mag_uT']} µT<br>
                <b>Baseline Field:</b> {mag_feats['baseline_mag_uT']} µT<br>
                <b>Anomaly ΔB:</b> {mag_feats['magnetic_anomaly_uT']} µT
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

with ecol4:
    st.markdown(
        f"""
        <div class="glass-card">
            <h4>🌡️ Environmental</h4>
            <div class="metric-value" style="color:#34D399;">{target_data['environmental_score']:.2f}</div>
            <p style="color:#94A3B8; font-size:0.85rem; margin-top:0.5rem;">
                <b>Temperature:</b> {target_data['temperature_C']} °C<br>
                <b>Turbidity:</b> {target_data['turbidity_NTU']} NTU<br>
                <b>Depth:</b> {target_data['depth_m']} m
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )


# ==============================================================================
# SECTION 5 & 6: SPECTRAL SIGNATURE & MAGNETIC PROFILE
# ==============================================================================
st.markdown("---")
st.subheader("📈 Diagnostic Sensor Profiles")

col_spec_plot, col_mag_plot = st.columns(2)

with col_spec_plot:
    fig_spec = plot_spectral_signature_plotly(target_data, title=f"8-Band Spectral Curve - {target_data['target_id']}")
    st.plotly_chart(fig_spec, use_container_width=True)

with col_mag_plot:
    fig_mag = plot_magnetic_profile_plotly(target_data, title=f"Magnetic Field Anomaly - {target_data['target_id']}")
    st.plotly_chart(fig_mag, use_container_width=True)


# ==============================================================================
# SECTION 7: ADAPTIVE RESCAN DEMO WORKFLOW
# ==============================================================================
st.markdown("---")
st.subheader("🔄 Adaptive Rescan Workflow Demonstration")

st.markdown(
    """
    **Workflow:** `INITIAL SCAN` ➔ `ANOMALY DETECTED` ➔ `ADAPTIVE RESCAN` ➔ `ADDITIONAL MEASUREMENTS` ➔ `UPDATED MPS & CONFIDENCE`
    """
)

# Benchmark rescan comparison using target data
initial_dict = target_data.copy()
initial_dict["is_rescanned"] = False
rescanned_dict, delta_metrics = perform_adaptive_rescan(initial_dict, fusion_weights)

rcol1, rcol2, rcol3 = st.columns(3)

with rcol1:
    st.markdown(
        f"""
        <div class="glass-card">
            <h4>1️⃣ Initial Baseline Scan</h4>
            <p><b>Target:</b> {delta_metrics['target_id']}</p>
            <p><b>MPS:</b> <span style="font-size:1.4rem; font-weight:700; color:#FBBF24;">{delta_metrics['initial_mps']}</span> / 100</p>
            <p><b>Confidence:</b> <span style="font-size:1.4rem; font-weight:700; color:#94A3B8;">{delta_metrics['initial_confidence']}%</span></p>
            <p><b>Agreement:</b> {delta_metrics['initial_agreement']}</p>
        </div>
        """,
        unsafe_allow_html=True
    )

with rcol2:
    st.markdown(
        f"""
        <div class="glass-card">
            <h4>2️⃣ Adaptive Rescan Mode</h4>
            <p><b>Integration Time:</b> 4× Increased</p>
            <p><b>Spectral Sampling:</b> Multi-Angle</p>
            <p><b>Noise Reduction:</b> Active Kalman Filter</p>
            <p><b>Status:</b> High Resolution Data Fused</p>
        </div>
        """,
        unsafe_allow_html=True
    )

with rcol3:
    st.markdown(
        f"""
        <div class="glass-card">
            <h4>3️⃣ Post-Rescan Verification</h4>
            <p><b>Updated MPS:</b> <span style="font-size:1.4rem; font-weight:700; color:#00F2FE;">{delta_metrics['rescanned_mps']}</span> <span style="color:#34D399;">(+{delta_metrics['mps_delta']})</span></p>
            <p><b>Updated Confidence:</b> <span style="font-size:1.4rem; font-weight:700; color:#34D399;">{delta_metrics['rescanned_confidence']}%</span> <span style="color:#34D399;">(+{delta_metrics['confidence_delta']}%)</span></p>
            <p><b>Agreement:</b> {delta_metrics['rescanned_agreement']}</p>
        </div>
        """,
        unsafe_allow_html=True
    )


# ==============================================================================
# SECTION 8: AI MODEL PERFORMANCE
# ==============================================================================
st.markdown("---")
st.subheader("🤖 AI Classification Engine Performance")
st.caption("Machine Learning classification on synthetic survey data (scikit-learn Random Forest)")

rf_model, metrics, fig_cm, feature_names = train_and_evaluate_rf_model(df_fused)

ai_col1, ai_col2 = st.columns([1, 1.5])

with ai_col1:
    st.markdown(
        f"""
        <div class="glass-card">
            <h4>Model Metrics</h4>
            <p><b>Classifier:</b> Random Forest (100 Estimators)</p>
            <p><b>Accuracy:</b> <span style="color:#34D399; font-weight:700; font-size:1.2rem;">{metrics['accuracy']}%</span></p>
            <p><b>Precision:</b> <span style="color:#38BDF8; font-weight:700;">{metrics['precision']}%</span></p>
            <p><b>Recall:</b> <span style="color:#FBBF24; font-weight:700;">{metrics['recall']}%</span></p>
            <p><b>F1 Score:</b> <span style="color:#C084FC; font-weight:700;">{metrics['f1_score']}%</span></p>
            <hr style="border-color:#334155;">
            <p style="color:#F43F5E; font-size:0.8rem;">* Validation metrics evaluated on synthetic proof-of-concept dataset.</p>
        </div>
        """,
        unsafe_allow_html=True
    )

with ai_col2:
    st.plotly_chart(fig_cm, use_container_width=True)


# ==============================================================================
# SECTION 15: CSV EXPORT
# ==============================================================================
st.markdown("---")
st.subheader("📥 Export Survey Data & Report")

csv_data = df_fused.to_csv(index=False).encode('utf-8')

st.download_button(
    label="⬇️ Download Full Seabed Survey CSV Report",
    data=csv_data,
    file_name="aquaminer_sense_seabed_survey.csv",
    mime="text/csv",
)


# ==============================================================================
# SECTION 16: MANDATORY PROTOTYPE SCIENTIFIC LIMITATIONS
# ==============================================================================
st.markdown("---")
st.subheader("⚠️ Mandatory Prototype Limitations & Scientific Disclaimer")

st.warning(
    """
    1. **Simulated Data:** Sensor measurements (spectral, magnetic, visual, environmental) are procedurally generated for proof-of-concept software demonstration.
    2. **Synthetic Demonstration Classes:** Mineral classes (Polymetallic Nodules, Cobalt Crusts, Hydrothermal Sulphides, REE Sediments) represent synthetic proxy profiles.
    3. **Screening Tool:** The system performs preliminary prospectivity and anomaly screening rather than quantitative chemical/elemental identification.
    4. **Laboratory Calibration:** Physical deployment requires rigorous calibration with laboratory spectral libraries and geochemical ground truth samples.
    5. **Pressure Rating:** Real deep-ocean deployment requires pressure-rated titanium / glass spherical enclosures for abyssal depths (>4000 m).
    6. **Acoustic Positioning:** Real underwater localization requires Ultra-Short Baseline (USBL) acoustic positioning systems.
    7. **Geochemical Confirmation:** Final mineral reserve confirmation requires physical assays and core recovery.
    """
)


# ==============================================================================
# SECTION 17: FUTURE HARDWARE ARCHITECTURE
# ==============================================================================
st.markdown("---")
st.subheader("🛠️ Future Hardware Integration Architecture")

st.markdown(
    """
    ```
    ┌─────────────────┐   ┌─────────────────┐   ┌─────────────────┐   ┌─────────────────┐
    │  RGB Underwater │   │  AS7341 11-Chan │   │  RM3100-Class   │   │  Env Sensors    │
    │     Camera      │   │ Spectral Sensor │   │  Magnetometer   │   │ Temp/Turb/Depth │
    └────────┬────────┘   └────────┬────────┘   └────────┬────────┘   └────────┬────────┘
             │                     │                     │                     │
             └─────────────────────┼─────────────────────┴─────────────────────┘
                                   │
                                   ▼
                       ┌──────────────────────┐
                       │  ESP32 Microcontroller│
                       │  Data Logger & Sync  │
                       └───────────┬──────────┘
                                   │
                                   ▼
                       ┌──────────────────────┐
                       │  Sensor Fusion Engine│
                       │  MPS & Confidence    │
                       └───────────┬──────────┘
                                   │
                                   ▼
                       ┌──────────────────────┐
                       │   Interactive Map    │
                       │ & ROV Target Rec.    │
                       └──────────────────────┘
    ```
    """
)

# Footer
st.markdown("---")
st.caption("AquaMiner-Sense © 2026 Smart India Hackathon | Developed for Ocean Mineral Reconnaissance Software Proof-of-Concept")
