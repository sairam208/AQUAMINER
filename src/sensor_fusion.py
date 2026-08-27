"""
AquaMiner-Sense - Central Sensor Fusion & Confidence Engine
Fuses multimodal ocean-bottom sensor inputs (Visual, Spectral, Magnetic, Environmental, Spatial)
into a unified Mineral Prospectivity Score (MPS, 0-100) and an explainable Confidence Score (0-100%).

DISCLAIMER: SIMULATED SENSOR DATA – SOFTWARE PROOF OF CONCEPT
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple


def calculate_mps_and_confidence(
    row: Dict[str, Any],
    weights: Dict[str, float] = None
) -> Dict[str, Any]:
    """
    Calculate Mineral Prospectivity Score (MPS) and Explainable Confidence Score.
    
    Args:
        row: Dictionary containing visual_score, spectral_score, magnetic_score, environmental_score, spatial_score.
        weights: Dictionary specifying relative fusion weights (must sum to ~1.0).
        
    Returns:
        Dict containing mps (0-100), confidence (0-100%), sensor_agreement, priority, and recommendation text.
    """
    if weights is None:
        weights = {
            "visual": 0.35,
            "spectral": 0.30,
            "magnetic": 0.20,
            "environmental": 0.10,
            "spatial": 0.05
        }
        
    # Extract normalized 0-1 sensor scores
    sv = float(row.get("visual_score", 0.0))
    ss = float(row.get("spectral_score", 0.0))
    sm = float(row.get("magnetic_score", 0.0))
    se = float(row.get("environmental_score", 0.0))
    ssp = float(row.get("spatial_score", (sv + ss + sm) / 3.0))
    
    # 1. Weighted Linear Fusion (MPS 0 to 100)
    raw_mps = (
        weights["visual"] * sv +
        weights["spectral"] * ss +
        weights["magnetic"] * sm +
        weights["environmental"] * se +
        weights["spatial"] * ssp
    )
    mps = round(float(np.clip(raw_mps * 100.0, 0.0, 100.0)), 1)
    
    # 2. Explainable Confidence Score based on Sensor Agreement
    # Core sensors: visual, spectral, magnetic
    core_scores = [sv, ss, sm]
    score_std = float(np.std(core_scores))
    score_mean = float(np.mean(core_scores)) + 1e-6
    
    # Coefficient of variation / variance measure
    agreement_factor = 1.0 - (score_std / (score_mean + 0.3))
    agreement_factor = float(np.clip(agreement_factor, 0.4, 1.0))
    
    # Base confidence scales with agreement factor and sampling quality
    is_rescanned = bool(row.get("is_rescanned", False))
    rescan_boost = 18.0 if is_rescanned else 0.0
    
    base_confidence = 55.0 + 35.0 * agreement_factor + rescan_boost
    confidence = round(float(np.clip(base_confidence, 45.0, 98.0)), 1)
    
    if agreement_factor >= 0.82:
        sensor_agreement = "HIGH"
    elif agreement_factor >= 0.65:
        sensor_agreement = "MEDIUM"
    else:
        sensor_agreement = "LOW"
        
    # 3. Priority categorization
    if mps >= 75.0:
        priority = "HIGH"
    elif mps >= 50.0:
        priority = "MEDIUM"
    else:
        priority = "LOW"
        
    # 4. Recommendation Engine Logic
    rec_text = generate_exploration_recommendation(
        mps, confidence, sensor_agreement, priority, row.get("ground_truth_class", "Normal Sediment")
    )
    
    return {
        "mps": mps,
        "confidence": confidence,
        "sensor_agreement": sensor_agreement,
        "priority": priority,
        "recommendation": rec_text
    }


def generate_exploration_recommendation(
    mps: float,
    confidence: float,
    sensor_agreement: str,
    priority: str,
    gt_class: str
) -> str:
    """Generate detailed ROV/AUV/geochemical exploration recommendation."""
    if priority == "HIGH":
        if sensor_agreement == "HIGH" or confidence >= 85.0:
            return (
                f"HIGH PRIORITY TARGET – Strong multimodal confirmation ({gt_class} indication). "
                "Immediate detailed ROV / AUV bathymetric transect and geochemical core sampling recommended."
            )
        else:
            return (
                "HIGH PRIORITY ANOMALY – High prospectivity score but sensor disagreement detected. "
                "Execute Adaptive Rescan to increase spectral/magnetic resolution before committing ROV assets."
            )
    elif priority == "MEDIUM":
        if confidence >= 70.0:
            return (
                "MEDIUM PRIORITY TARGET – Moderate mineral prospectivity indication. "
                "Secondary survey recommended during vessel return transect."
            )
        else:
            return (
                "MODERATE ANOMALY – Low sensor agreement. Secondary adaptive rescan recommended."
            )
    else:
        return "LOW PRIORITY – Standard abyssal sediment plain. Continue baseline scout survey."


def batch_fuse_survey_data(
    df: pd.DataFrame,
    weights: Dict[str, float] = None
) -> pd.DataFrame:
    """Apply sensor fusion across all rows in survey dataframe."""
    df_out = df.copy()
    
    mps_list, conf_list, agree_list, prio_list, rec_list = [], [], [], [], []
    
    for idx, row in df_out.iterrows():
        res = calculate_mps_and_confidence(row, weights)
        mps_list.append(res["mps"])
        conf_list.append(res["confidence"])
        agree_list.append(res["sensor_agreement"])
        prio_list.append(res["priority"])
        rec_list.append(res["recommendation"])
        
    df_out["MPS"] = mps_list
    df_out["confidence"] = conf_list
    df_out["sensor_agreement"] = agree_list
    df_out["priority"] = prio_list
    df_out["recommendation"] = rec_list
    
    return df_out
