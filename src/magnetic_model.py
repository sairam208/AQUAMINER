"""
AquaMiner-Sense - Simulated Magnetometer Model
Simulates magnetic field anomalies against baseline (~42.0 µT, e.g. RM3100-class magnetometer)
and provides spatial magnetic anomaly filtering and profile visualization.

DISCLAIMER: SIMULATED SENSOR DATA – SOFTWARE PROOF OF CONCEPT
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from typing import Dict, Any


def compute_magnetic_features(row_or_dict: Dict[str, Any]) -> Dict[str, float]:
    """
    Compute key magnetic anomaly indicators.
    
    Args:
        row_or_dict: Dict or row containing measured_mag_uT, baseline_mag_uT.
        
    Returns:
        Dict containing anomaly intensity and normalized magnetic score.
    """
    measured = float(row_or_dict.get("measured_mag_uT", 42.0))
    baseline = float(row_or_dict.get("baseline_mag_uT", 42.0))
    anomaly = measured - baseline
    
    # Normalized score indicator (0 to 1 scale for anomalies up to 10 uT)
    norm_score = float(np.clip(abs(anomaly) / 8.0, 0.0, 1.0))
    
    return {
        "measured_mag_uT": round(measured, 2),
        "baseline_mag_uT": round(baseline, 2),
        "magnetic_anomaly_uT": round(anomaly, 2),
        "norm_mag_score": round(norm_score, 3)
    }


def plot_magnetic_profile_plotly(row: Dict[str, Any], title: str = "Magnetic Field Anomaly Profile") -> go.Figure:
    """
    Generate an interactive Plotly bar/scatter chart illustrating magnetic baseline vs anomaly.
    """
    measured = float(row.get("measured_mag_uT", 42.0))
    baseline = float(row.get("baseline_mag_uT", 42.0))
    anomaly = float(row.get("mag_anomaly_uT", 0.0))
    
    categories = ["Baseline Field", "Measured Field", "Anomaly Intensity"]
    values = [baseline, measured, abs(anomaly)]
    colors = ["#4A5568", "#38BDF8", "#F43F5E" if anomaly > 1.5 else "#34D399"]
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        x=categories,
        y=values,
        marker_color=colors,
        text=[f"{v:.2f} µT" for v in values],
        textposition="auto",
        width=0.4
    ))
    
    fig.update_layout(
        title=dict(text=f"<b>{title}</b>", font=dict(color="#FFFFFF", size=15)),
        yaxis=dict(
            title="Magnetic Flux Density (µT)",
            gridcolor="#2A3B50",
            range=[0, max(measured * 1.15, 50.0)],
            tickfont=dict(color="#E0E6ED")
        ),
        xaxis=dict(tickfont=dict(color="#E0E6ED")),
        paper_bgcolor="rgba(15, 23, 42, 0.8)",
        plot_bgcolor="rgba(15, 23, 42, 0.8)",
        font=dict(color="#E0E6ED"),
        margin=dict(l=40, r=40, t=40, b=40),
        height=320
    )
    
    return fig
