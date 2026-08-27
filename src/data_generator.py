"""
AquaMiner-Sense - Synthetic Survey Data Generator
Generates a 20x20 synthetic seabed survey grid with spatially coherent mineral anomaly zones:
- Polymetallic Nodule Zone
- Cobalt-Rich Crust Zone
- Hydrothermal-Sulphide-Like Anomaly (Target #07)
- REE-Sediment-Like Anomaly
- Normal Sediment

DISCLAIMER: SIMULATED SENSOR DATA – SOFTWARE PROOF OF CONCEPT
"""

import os
import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any

# Define spectral channel wavelengths in nanometers
SPECTRAL_WAVELENGTHS = [450, 500, 550, 570, 600, 650, 700, 850]

# Class Names
CLASSES = [
    "Normal Sediment",
    "Polymetallic Nodule Zone",
    "Cobalt-Rich Crust Zone",
    "Hydrothermal Sulphide Anomaly",
    "REE Sediment Anomaly"
]


def generate_synthetic_survey(grid_size: int = 20, seed: int = 42) -> pd.DataFrame:
    """
    Generate synthetic survey dataset across an N x N grid.
    
    Args:
        grid_size: Size of the square grid (default 20 -> 400 points).
        seed: Random seed for reproducibility.
        
    Returns:
        pd.DataFrame containing synthetic survey grid details.
    """
    np.random.seed(seed)
    
    rows = []
    
    # Define center coordinates for coherent spatial anomaly clusters
    nodule_center = (15.0, 4.0)
    crust_center = (4.0, 15.0)
    sulphide_center = (7.0, 12.0)  # TARGET #07 location
    ree_center = (14.0, 14.0)
    
    for x in range(grid_size):
        for y in range(grid_size):
            target_id = f"TARGET #{(x * grid_size + y + 1):02d}"
            
            # Distance calculations to anomaly centers (Gaussian decay)
            dist_nodule = np.sqrt((x - nodule_center[0])**2 + (y - nodule_center[1])**2)
            dist_crust = np.sqrt((x - crust_center[0])**2 + (y - crust_center[1])**2)
            dist_sulphide = np.sqrt((x - sulphide_center[0])**2 + (y - sulphide_center[1])**2)
            dist_ree = np.sqrt((x - ree_center[0])**2 + (y - ree_center[1])**2)
            
            w_nodule = np.exp(- (dist_nodule / 2.5) ** 2)
            w_crust = np.exp(- (dist_crust / 2.2) ** 2)
            w_sulphide = np.exp(- (dist_sulphide / 1.8) ** 2)
            w_ree = np.exp(- (dist_ree / 2.0) ** 2)
            
            # Determine dominant synthetic class based on spatial proximity
            weights = [0.25, w_nodule, w_crust, w_sulphide, w_ree]
            max_idx = np.argmax(weights)
            
            if weights[max_idx] < 0.35:
                ground_truth = "Normal Sediment"
            else:
                ground_truth = CLASSES[max_idx]
                
            # Depth model: general abyssal plain 4100m - 4300m with seamount topography near crust/sulphide
            base_depth = 4200.0 - 150.0 * np.sin(x / 3.0) * np.cos(y / 3.0)
            if ground_truth == "Cobalt-Rich Crust Zone":
                base_depth -= 250.0 * w_crust  # Seamount flank
            depth = round(float(base_depth + np.random.normal(0, 10)), 1)
            
            # Visual Score generation (0.0 to 1.0)
            if ground_truth == "Polymetallic Nodule Zone":
                visual_score = 0.75 + 0.20 * w_nodule + np.random.normal(0, 0.03)
                nodule_density = round(float(15.0 + 35.0 * w_nodule + np.random.normal(0, 2)), 1)
            elif ground_truth == "Cobalt-Rich Crust Zone":
                visual_score = 0.70 + 0.22 * w_crust + np.random.normal(0, 0.03)
                nodule_density = round(float(5.0 + 10.0 * w_crust + np.random.normal(0, 1)), 1)
            elif ground_truth == "Hydrothermal Sulphide Anomaly":
                visual_score = 0.80 + 0.15 * w_sulphide + np.random.normal(0, 0.03)
                nodule_density = round(float(2.0 + 5.0 * w_sulphide + np.random.normal(0, 1)), 1)
            elif ground_truth == "REE Sediment Anomaly":
                visual_score = 0.40 + 0.20 * w_ree + np.random.normal(0, 0.04)
                nodule_density = round(float(1.0 + 3.0 * w_ree + np.random.normal(0, 0.5)), 1)
            else:
                visual_score = 0.15 + np.random.uniform(0.0, 0.20)
                nodule_density = round(float(max(0.0, np.random.normal(1.0, 0.5))), 1)
            visual_score = float(np.clip(visual_score, 0.05, 0.98))
            
            # Spectral Score generation & 8-band reflectances
            base_curve = np.array([0.15, 0.18, 0.22, 0.25, 0.24, 0.21, 0.18, 0.14])
            
            if ground_truth == "Polymetallic Nodule Zone":
                spectral_score = 0.82 + 0.14 * w_nodule + np.random.normal(0, 0.03)
                curve = base_curve * (1.5 + 0.8 * w_nodule) + np.array([0.05, 0.08, 0.12, 0.15, 0.14, 0.12, 0.10, 0.08])
            elif ground_truth == "Cobalt-Rich Crust Zone":
                spectral_score = 0.65 + 0.20 * w_crust + np.random.normal(0, 0.03)
                curve = base_curve * (1.2 + 0.5 * w_crust) + np.array([0.02, 0.04, 0.06, 0.08, 0.09, 0.11, 0.12, 0.15])
            elif ground_truth == "Hydrothermal Sulphide Anomaly":
                spectral_score = 0.85 + 0.12 * w_sulphide + np.random.normal(0, 0.03)
                # Strong absorption/reflection signatures in 600-850nm (iron-copper sulphides)
                curve = base_curve + np.array([0.10, 0.15, 0.20, 0.28, 0.35, 0.40, 0.38, 0.30]) * w_sulphide
            elif ground_truth == "REE Sediment Anomaly":
                spectral_score = 0.88 + 0.10 * w_ree + np.random.normal(0, 0.03)
                # Distinct neodymium/europium absorption dips at 570nm and 700nm
                curve = base_curve + np.array([0.12, 0.18, 0.25, 0.08, 0.22, 0.26, 0.10, 0.28]) * w_ree
            else:
                spectral_score = 0.12 + np.random.uniform(0.0, 0.18)
                curve = base_curve + np.random.normal(0, 0.01, size=8)
                
            spectral_score = float(np.clip(spectral_score, 0.05, 0.98))
            curve = np.clip(curve, 0.02, 0.95)
            
            # Magnetic field simulation (Baseline ~ 42.0 uT)
            baseline_mag = 42.0
            if ground_truth == "Cobalt-Rich Crust Zone":
                mag_anomaly = 4.5 + 3.8 * w_crust + np.random.normal(0, 0.3)
                mag_score = 0.85 + 0.12 * w_crust
            elif ground_truth == "Hydrothermal Sulphide Anomaly":
                mag_anomaly = 2.8 + 2.5 * w_sulphide + np.random.normal(0, 0.3)
                mag_score = 0.72 + 0.15 * w_sulphide
            elif ground_truth == "Polymetallic Nodule Zone":
                mag_anomaly = 1.2 + 1.5 * w_nodule + np.random.normal(0, 0.2)
                mag_score = 0.50 + 0.20 * w_nodule
            elif ground_truth == "REE Sediment Anomaly":
                mag_anomaly = 0.5 + 0.8 * w_ree + np.random.normal(0, 0.2)
                mag_score = 0.35 + 0.15 * w_ree
            else:
                mag_anomaly = np.random.normal(0.0, 0.3)
                mag_score = 0.10 + np.random.uniform(0.0, 0.15)
                
            mag_score = float(np.clip(mag_score, 0.05, 0.98))
            measured_mag = round(float(baseline_mag + mag_anomaly), 2)
            mag_anomaly = round(float(mag_anomaly), 2)
            
            # Environmental metrics simulation
            base_temp = 2.1  # abyssal bottom water temp in °C
            base_turb = 1.5  # NTU
            
            if ground_truth == "Hydrothermal Sulphide Anomaly":
                temp = round(float(base_temp + 2.4 * w_sulphide + np.random.normal(0, 0.1)), 2)
                turbidity = round(float(base_turb + 22.0 * w_sulphide + np.random.normal(0, 1.0)), 1)
                env_score = 0.92 * w_sulphide + 0.08
            elif ground_truth == "Polymetallic Nodule Zone":
                temp = round(float(base_temp + np.random.normal(0, 0.05)), 2)
                turbidity = round(float(base_turb + 2.0 * w_nodule + np.random.normal(0, 0.2)), 1)
                env_score = 0.25
            else:
                temp = round(float(base_temp + np.random.normal(0, 0.05)), 2)
                turbidity = round(float(base_turb + np.random.uniform(0, 0.5)), 1)
                env_score = 0.15 + np.random.uniform(0.0, 0.10)
                
            env_score = float(np.clip(env_score, 0.05, 0.98))
            
            # Spatial context score (derived from neighborhood smoothing)
            spatial_score = float(np.clip((visual_score + spectral_score + mag_score) / 3.0, 0.0, 1.0))
            
            # Rescan state initialization
            is_rescanned = False
            
            row_dict = {
                "target_id": target_id,
                "x": x,
                "y": y,
                "depth_m": depth,
                "ground_truth_class": ground_truth,
                "visual_score": round(visual_score, 3),
                "spectral_score": round(spectral_score, 3),
                "magnetic_score": round(mag_score, 3),
                "environmental_score": round(env_score, 3),
                "spatial_score": round(spatial_score, 3),
                "measured_mag_uT": measured_mag,
                "baseline_mag_uT": baseline_mag,
                "mag_anomaly_uT": mag_anomaly,
                "temperature_C": temp,
                "turbidity_NTU": turbidity,
                "nodule_density_kg_m2": nodule_density,
                "is_rescanned": is_rescanned
            }
            
            # Add spectral channel values
            for idx, wl in enumerate(SPECTRAL_WAVELENGTHS):
                row_dict[f"spec_{wl}nm"] = round(float(curve[idx]), 4)
                
            rows.append(row_dict)
            
    df = pd.DataFrame(rows)
    return df


def save_synthetic_data(df: pd.DataFrame, output_path: str = "data/sensor_data.csv") -> str:
    """Save generated dataframe to CSV file."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    return output_path


if __name__ == "__main__":
    df_survey = generate_synthetic_survey(grid_size=20, seed=42)
    path = save_synthetic_data(df_survey)
    print(f"Synthetic survey dataset generated with {len(df_survey)} locations saved to {path}")
