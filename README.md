# AquaMiner-Sense 🌊

**Low-Cost Deployable Ocean-Bottom Sensor System for Deep-Ocean Mineral Exploration (Software Proof-of-Concept)**

*Developed for Smart India Hackathon (SIH 2026)*

> [!IMPORTANT]
> **SIMULATED SENSOR DATA – SOFTWARE PROOF OF CONCEPT**  
> All sensor measurements (visual, spectral, magnetic, environmental) in this prototype are procedurally generated to validate the end-to-end sensor-fusion and adaptive exploration decision-support workflow.

---

## 📌 Problem Statement

"Design and develop a low-cost deployable ocean-bottom sensor that can be released from a research vessel during surveys to detect and map metal-rich seabed deposits, including polymetallic nodules, hydrothermal sulphides, cobalt-rich crusts and rare-earth-element-bearing sediments, providing a rapid and cost-effective tool for deep-ocean mineral exploration."

---

## 💡 Solution Concept

**AquaMiner-Sense** is an adaptive multimodal seabed reconnaissance software proof-of-concept. It demonstrates a **Scout → Fuse → Score → Rescan → Rank → Map → Recommend** decision pipeline to screen deep-ocean seabed areas rapidly and cost-effectively prior to deploying expensive Remotely Operated Vehicles (ROVs), Autonomous Underwater Vehicles (AUVs), or geochemical drill rigs.

---

## 🏗️ Project Architecture

```
aquaminer-sense/
│
├── app.py                    # Main Interactive Streamlit Dashboard
├── requirements.txt          # Python Dependencies
├── README.md                 # Project Documentation & SIH Guide
│
├── data/
│   ├── sensor_data.csv       # Pre-generated synthetic 20x20 survey dataset
│   └── images/               # Sample procedural seabed camera views
│
├── src/
│   ├── __init__.py
│   ├── data_generator.py     # 20x20 grid generator with spatially coherent mineral anomalies
│   ├── preprocessing.py      # Feature scaling & Scikit-Learn Random Forest Classifier
│   ├── vision_model.py       # Procedural seabed renderer & CV feature extraction (contours/texture)
│   ├── spectral_model.py     # 8-band multispectral model & diagnostic band ratios
│   ├── magnetic_model.py     # Magnetometer anomaly calculation against ~42 uT baseline
│   ├── sensor_fusion.py      # Central Mineral Prospectivity Score (MPS) & Confidence Engine
│   ├── adaptive_rescan.py    # Triggered rescan mode for high-MPS anomaly targets
│   └── mapping.py            # Plotly 2D interactive seabed heatmap & highlight markers
│
└── outputs/                  # Exported survey CSV reports
```

---

## 🔬 Sensor Fusion Methodology

### 1. Mineral Prospectivity Score (MPS)
The system calculates a normalized **MPS (0 – 100)** using a user-configurable weighted fusion formula:

$$\text{MPS} = 100 \times \left( w_v \cdot S_v + w_s \cdot S_s + w_m \cdot S_m + w_e \cdot S_e + w_{sp} \cdot S_{sp} \right)$$

*Default Fusion Weights:*
- **Visual Score ($w_v$):** 35%
- **Spectral Score ($w_s$):** 30%
- **Magnetic Anomaly ($w_m$):** 20%
- **Environmental Score ($w_e$):** 10%
- **Spatial Context ($w_{sp}$):** 5%

### 2. Explainable Confidence Score (0 – 100%)
Confidence reflects the degree of agreement among independent sensor channels:
- **High Sensor Agreement:** Visual, Spectral, and Magnetic sensors all indicate high anomaly $\rightarrow$ **Confidence 90% – 98%**.
- **Sensor Disagreement:** Visual score high but Spectral/Magnetic low $\rightarrow$ **Confidence 50% – 65%** (Triggers adaptive rescan requirement).

---

## 🔄 Adaptive Rescan Mechanism

When initial baseline scouting detects a target with **MPS $\ge$ Threshold (e.g., 70)**:
1. The system automatically flags the target for **Adaptive Rescan**.
2. Simulates 4× integration time, multi-angle illumination, and active filtering.
3. Measurement noise decreases, updating the MPS and boosting confidence (e.g. `TARGET #07` initial MPS 78, confidence 72% $\rightarrow$ post-rescan MPS 91, confidence 93%).

---

## 🚀 Quickstart & Installation

### Requirements
- Python 3.11+
- Internet access NOT required during execution.

### Installation
```bash
# 1. Clone repository / Navigate to directory
cd aquaminer-sense

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch Streamlit Application
streamlit run app.py
```

The application will launch locally at `http://localhost:8501`.

---

## ⏱️ 2-Minute SIH Demonstration Guide

For Smart India Hackathon evaluators, follow this recommended walkthrough:

1. **Launch Dashboard:** Open `http://localhost:8501`.
2. **Review Map:** Observe the interactive 2D Heatmap. Note `TARGET #07` highlighted in cyan.
3. **Inspect Target #07:** Select `TARGET #07` from the dropdown. Note the hydrothermal sulphide seabed camera view, 8-band spectral absorption curve, and magnetic anomaly.
4. **Observe Baseline Scores:** Note initial MPS ~78 and Confidence ~72% (Medium Agreement).
5. **Click "Execute Adaptive Rescan":** Watch the system simulate high-resolution resampling. Note MPS update to ~91 and Confidence jump to ~93% (High Agreement).
6. **Target Recommendation:** Review the automated recommendation recommending immediate ROV/AUV transect and core sampling.
7. **Export Data:** Click `Download Full Seabed Survey CSV Report`.

---

## 🛠️ Future Hardware Integration Plan

When transitioning from software prototype to physical hardware:
- **RGB Camera:** Low-light sensor with high-power pulse LED illumination.
- **Multispectral Sensor:** AS7341 11-channel spectral sensor (405nm – 940nm).
- **Magnetometer:** PNI RM3100 high-resolution geomagnetic sensor.
- **Environmental:** NTC Thermistor, Optical Turbidity, Keller Pressure sensor.
- **Controller:** ESP32-S3 microcontroller with SD card logger & acoustic modem interface.
- **Housing:** Pressure-rated titanium or thick-walled acrylic vessel rated to >400 bar.

---

## ⚠️ Prototype Scientific Limitations

1. Sensor measurements are procedurally simulated for software proof-of-concept demonstration.
2. Mineral deposit classes represent synthetic proxy profiles for screening purposes.
3. The tool performs anomaly prospectivity screening rather than elemental quantitative analysis.
4. Physical deployment requires laboratory calibration with ground-truth mineral samples.
5. Real ocean positioning requires acoustic USBL transponders.

---

## 🏆 SIH Key Differentiators

1. Low-cost multimodal sensor fusion vs single-sensor towing.
2. Explainable agreement-based confidence scoring.
3. Event-triggered adaptive rescan to minimize power and survey time.
4. Interactive scout-to-confirm exploration decision engine.
