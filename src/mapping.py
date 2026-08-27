"""
AquaMiner-Sense - Interactive 2D Seabed Prospectivity Map
Renders an interactive Plotly 2D heatmap grid displaying Mineral Prospectivity Scores (MPS),
confidence values, sensor breakdown, and highlight markers for selected exploration targets.

DISCLAIMER: SIMULATED SENSOR DATA – SOFTWARE PROOF OF CONCEPT
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, Any, Optional


def create_prospectivity_map_plotly(
    df: pd.DataFrame,
    selected_target_id: Optional[str] = None,
    grid_size: int = 20
) -> go.Figure:
    """
    Generate an interactive 2D Plotly seabed prospectivity heatmap.
    
    Args:
        df: Processed survey DataFrame containing X, Y, MPS, confidence, priority, target_id.
        selected_target_id: Currently highlighted target ID.
        grid_size: Grid size N x N.
        
    Returns:
        Plotly Figure object.
    """
    # Pivot MPS to 2D matrix for background heatmap
    pivot_mps = df.pivot(index="y", columns="x", values="MPS").values
    
    fig = go.Figure()
    
    # 1. 2D Heatmap Base
    fig.add_trace(go.Heatmap(
        z=pivot_mps,
        x=list(range(grid_size)),
        y=list(range(grid_size)),
        colorscale="Turbo",  # High contrast scientific palette
        zmin=0,
        zmax=100,
        colorbar=dict(
            title=dict(text="MPS (0-100)", font=dict(color="#FFFFFF", size=13)),
            tickfont=dict(color="#E0E6ED"),
            len=0.9
        ),
        hoverinfo="skip"
    ))
    
    # 2. Scatter Overlay for interactive hover and click selection
    hover_text = []
    for _, row in df.iterrows():
        text = (
            f"<b>{row['target_id']}</b><br>"
            f"<b>Class Indication:</b> {row['ground_truth_class']}<br>"
            f"<b>MPS:</b> {row['MPS']} / 100<br>"
            f"<b>Confidence:</b> {row['confidence']}% ({row['sensor_agreement']} Agreement)<br>"
            f"<b>Depth:</b> {row['depth_m']} m<br>"
            f"<b>Visual Score:</b> {row['visual_score']}<br>"
            f"<b>Spectral Score:</b> {row['spectral_score']}<br>"
            f"<b>Magnetic Anomaly:</b> {row['mag_anomaly_uT']} µT<br>"
            f"<b>Priority:</b> {row['priority']}"
        )
        hover_text.append(text)
        
    fig.add_trace(go.Scatter(
        x=df["x"],
        y=df["y"],
        mode="markers",
        marker=dict(
            size=14,
            color=df["MPS"],
            colorscale="Turbo",
            cmin=0,
            cmax=100,
            showscale=False,
            line=dict(color="#0F172A", width=1.5)
        ),
        text=hover_text,
        hoverinfo="text",
        customdata=df["target_id"],
        name="Survey Point"
    ))
    
    # 3. Highlight currently selected target with animated ring marker
    if selected_target_id:
        target_row = df[df["target_id"] == selected_target_id]
        if not target_row.empty:
            tx = target_row["x"].values[0]
            ty = target_row["y"].values[0]
            tmps = target_row["MPS"].values[0]
            
            fig.add_trace(go.Scatter(
                x=[tx],
                y=[ty],
                mode="markers+text",
                marker=dict(
                    size=26,
                    color="rgba(255, 255, 255, 0.2)",
                    line=dict(color="#00F2FE", width=3.5),
                    symbol="circle"
                ),
                text=[f"  <b>{selected_target_id}</b>"],
                textposition="top right",
                textfont=dict(color="#00F2FE", size=14),
                name="Selected Target",
                showlegend=False,
                hoverinfo="skip"
            ))
            
    fig.update_layout(
        title=dict(
            text="<b>Seabed Mineral Prospectivity Heatmap (20 × 20 Grid)</b>",
            font=dict(color="#FFFFFF", size=16)
        ),
        xaxis=dict(
            title="X Grid Coordinate (East-West)",
            gridcolor="#2A3B50",
            dtick=2,
            tickfont=dict(color="#E0E6ED")
        ),
        yaxis=dict(
            title="Y Grid Coordinate (North-South)",
            gridcolor="#2A3B50",
            dtick=2,
            tickfont=dict(color="#E0E6ED")
        ),
        paper_bgcolor="rgba(15, 23, 42, 0.85)",
        plot_bgcolor="rgba(15, 23, 42, 0.85)",
        font=dict(color="#E0E6ED"),
        margin=dict(l=50, r=40, t=50, b=50),
        height=520
    )
    
    return fig
