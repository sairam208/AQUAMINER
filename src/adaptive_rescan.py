"""
AquaMiner-Sense - Adaptive Rescan Engine
Implements an event-triggered adaptive exploration mechanism. When initial baseline scouting
detects an anomaly (MPS >= threshold), the sensor system triggers high-resolution rescan mode
(increased integration time, multi-angle lighting, reduced noise), updating MPS and confidence.

DISCLAIMER: SIMULATED SENSOR DATA – SOFTWARE PROOF OF CONCEPT
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple
from src.sensor_fusion import calculate_mps_and_confidence


def perform_adaptive_rescan(
    target_row: Dict[str, Any],
    weights: Dict[str, float] = None
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Perform adaptive rescan on a single target location.
    
    Args:
        target_row: Dictionary of initial baseline measurements.
        weights: Sensor fusion weights.
        
    Returns:
        Tuple of (updated_target_dict, delta_metrics_dict)
    """
    initial_res = calculate_mps_and_confidence(target_row, weights)
    initial_mps = initial_res["mps"]
    initial_conf = initial_res["confidence"]
    
    # Create updated copy with enhanced rescan measurements
    rescanned_row = target_row.copy()
    rescanned_row["is_rescanned"] = True
    
    gt_class = target_row.get("ground_truth_class", "Normal Sediment")
    
    # 1. Refine sensor scores by simulating noise reduction and multi-sample averaging
    if gt_class == "Hydrothermal Sulphide Anomaly":
        # Target #07 behavior
        rescanned_row["visual_score"] = float(np.clip(target_row["visual_score"] + 0.10, 0.0, 0.98))
        rescanned_row["spectral_score"] = float(np.clip(target_row["spectral_score"] + 0.12, 0.0, 0.98))
        rescanned_row["magnetic_score"] = float(np.clip(target_row["magnetic_score"] + 0.08, 0.0, 0.98))
        rescanned_row["environmental_score"] = float(np.clip(target_row["environmental_score"] + 0.05, 0.0, 0.98))
    elif gt_class in ["Polymetallic Nodule Zone", "Cobalt-Rich Crust Zone", "REE Sediment Anomaly"]:
        rescanned_row["visual_score"] = float(np.clip(target_row["visual_score"] + 0.08, 0.0, 0.98))
        rescanned_row["spectral_score"] = float(np.clip(target_row["spectral_score"] + 0.09, 0.0, 0.98))
        rescanned_row["magnetic_score"] = float(np.clip(target_row["magnetic_score"] + 0.07, 0.0, 0.98))
    else:
        # False positive filtering - normal sediment scores decrease slightly to baseline
        rescanned_row["visual_score"] = float(np.clip(target_row["visual_score"] - 0.05, 0.05, 0.95))
        rescanned_row["spectral_score"] = float(np.clip(target_row["spectral_score"] - 0.05, 0.05, 0.95))
        
    rescanned_row["spatial_score"] = float(np.clip(
        (rescanned_row["visual_score"] + rescanned_row["spectral_score"] + rescanned_row["magnetic_score"]) / 3.0, 0.0, 1.0
    ))
    
    updated_res = calculate_mps_and_confidence(rescanned_row, weights)
    rescanned_row.update(updated_res)
    
    delta_metrics = {
        "target_id": target_row.get("target_id", "Target"),
        "initial_mps": initial_mps,
        "rescanned_mps": updated_res["mps"],
        "mps_delta": round(updated_res["mps"] - initial_mps, 1),
        "initial_confidence": initial_conf,
        "rescanned_confidence": updated_res["confidence"],
        "confidence_delta": round(updated_res["confidence"] - initial_conf, 1),
        "initial_agreement": initial_res["sensor_agreement"],
        "rescanned_agreement": updated_res["sensor_agreement"],
        "initial_priority": initial_res["priority"],
        "rescanned_priority": updated_res["priority"],
        "initial_recommendation": initial_res["recommendation"],
        "rescanned_recommendation": updated_res["recommendation"]
    }
    
    return rescanned_row, delta_metrics


def rescan_high_priority_targets(
    df: pd.DataFrame,
    threshold: float = 70.0,
    weights: Dict[str, float] = None
) -> Tuple[pd.DataFrame, int]:
    """
    Scan full dataframe and automatically execute rescan on all points exceeding threshold.
    
    Returns:
        Tuple of (updated_dataframe, count_rescanned)
    """
    df_out = df.copy()
    count_rescanned = 0
    
    for idx, row in df_out.iterrows():
        current_mps = float(row.get("MPS", 0.0))
        if current_mps >= threshold and not bool(row.get("is_rescanned", False)):
            updated_dict, _ = perform_adaptive_rescan(row.to_dict(), weights)
            for key, val in updated_dict.items():
                if key in df_out.columns:
                    df_out.at[idx, key] = val
            count_rescanned += 1
            
    return df_out, count_rescanned
