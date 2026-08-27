"""
AquaMiner-Sense - Simulated Multispectral Sensor Model
Simulates 8-band multispectral signatures (450nm to 850nm, e.g. AS7341-class sensor)
and calculates diagnostic spectral features (band ratios, band differences, REE absorption depth).

DISCLAIMER: SIMULATED SENSOR DATA – SOFTWARE PROOF OF CONCEPT
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from typing import Dict, List, Tuple, Any

SPECTRAL_WAVELENGTHS = [450, 500, 550, 570, 600, 650, 700, 850]


def extract_spectral_features(row_or_dict: Dict[str, Any]) -> Dict[str, float]:
    """
    Extract diagnostic spectral ratios and band indices from 8-channel reflectance values.
    
    Args:
        row_or_dict: Dictionary or DataFrame row containing spec_450nm .. spec_850nm.
        
    Returns:
        Dict containing key spectral indices.
    """
    r450 = float(row_or_dict.get("spec_450nm", 0.15))
    r500 = float(row_or_dict.get("spec_500nm", 0.18))
    r550 = float(row_or_dict.get("spec_550nm", 0.22))
    r570 = float(row_or_dict.get("spec_570nm", 0.25))
    r600 = float(row_or_dict.get("spec_600nm", 0.24))
    r650 = float(row_or_dict.get("spec_650nm", 0.21))
    r700 = float(row_or_dict.get("spec_700nm", 0.18))
    r850 = float(row_or_dict.get("spec_850nm", 0.14))
    
    # 1. Metallic Nodule Index (NIR / Blue Band Ratio)
    nir_blue_ratio = round(r850 / (r450 + 1e-6), 3)
    
    # 2. Sulphide Oxidation Index (Red / Green Band Ratio)
    red_green_ratio = round(r650 / (r550 + 1e-6), 3)
    
    # 3. REE Absorption Depth at 570nm (Nd/Eu absorption feature)
    ree_absorption_570 = round(((r550 + r600) / 2.0) - r570, 4)
    
    # 4. Total Integrated Reflectance (AUC equivalent)
    mean_reflectance = round(np.mean([r450, r500, r550, r570, r600, r650, r700, r850]), 4)
    
    return {
        "nir_blue_ratio": nir_blue_ratio,
        "red_green_ratio": red_green_ratio,
        "ree_absorption_570": ree_absorption_570,
        "mean_reflectance": mean_reflectance
    }


def plot_spectral_signature_plotly(row: Dict[str, Any], title: str = "Multispectral Reflectance Curve") -> go.Figure:
    """
    Generate an interactive Plotly continuous spectral curve figure.
    """
    wavelengths = SPECTRAL_WAVELENGTHS
    reflectances = [float(row[f"spec_{wl}nm"]) for wl in wavelengths]
    
    fig = go.Figure()
    
    # Draw smooth spline curve
    fig.add_trace(go.Scatter(
        x=wavelengths,
        y=reflectances,
        mode="lines+markers",
        name="Spectral Curve",
        line=dict(color="#00F2FE", width=3, shape="spline"),
        marker=dict(size=8, color="#4FACFE", symbol="diamond")
    ))
    
    fig.update_layout(
        title=dict(text=f"<b>{title}</b>", font=dict(color="#FFFFFF", size=15)),
        xaxis=dict(
            title="Wavelength (nm)",
            gridcolor="#2A3B50",
            tickmode="array",
            tickvals=wavelengths,
            tickfont=dict(color="#E0E6ED")
        ),
        yaxis=dict(
            title="Reflectance (Normalized)",
            gridcolor="#2A3B50",
            range=[0, 1.0],
            tickfont=dict(color="#E0E6ED")
        ),
        paper_bgcolor="rgba(15, 23, 42, 0.8)",
        plot_bgcolor="rgba(15, 23, 42, 0.8)",
        font=dict(color="#E0E6ED"),
        margin=dict(l=40, r=40, t=40, b=40),
        height=320
    )
    
    return fig
