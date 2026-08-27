"""
AquaMiner-Sense - Machine Learning Classifier Pipeline
Trains a scikit-learn Random Forest model on synthetic sensor data to classify seabed deposit types.
Evaluates accuracy, precision, recall, F1-score, and renders a confusion matrix.

DISCLAIMER: SYNTHETIC-DATA VALIDATION ONLY – SOFTWARE PROOF OF CONCEPT
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, precision_recall_fscore_support, confusion_matrix
from typing import Dict, Tuple, Any

SPECTRAL_WAVELENGTHS = [450, 500, 550, 570, 600, 650, 700, 850]


def train_and_evaluate_rf_model(
    df: pd.DataFrame
) -> Tuple[RandomForestClassifier, Dict[str, float], go.Figure, list]:
    """
    Train Random Forest classifier on synthetic survey data and evaluate metrics.
    
    Returns:
        Tuple of (trained_model, metrics_dict, confusion_matrix_figure, feature_names)
    """
    feature_cols = [
        "visual_score", "spectral_score", "magnetic_score", "environmental_score",
        "mag_anomaly_uT", "temperature_C", "turbidity_NTU", "depth_m"
    ] + [f"spec_{wl}nm" for wl in SPECTRAL_WAVELENGTHS]
    
    X = df[feature_cols]
    y = df["ground_truth_class"]
    
    # Train / Test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    
    rf = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)
    rf.fit(X_train, y_train)
    
    y_pred = rf.predict(X_test)
    
    acc = float(accuracy_score(y_test, y_pred))
    prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="weighted")
    
    metrics = {
        "accuracy": round(acc * 100.0, 1),
        "precision": round(float(prec) * 100.0, 1),
        "recall": round(float(rec) * 100.0, 1),
        "f1_score": round(float(f1) * 100.0, 1)
    }
    
    # Confusion Matrix Visualization
    labels = sorted(list(y.unique()))
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    
    fig_cm = px.imshow(
        cm,
        x=labels,
        y=labels,
        text_auto=True,
        color_continuous_scale="Viridis",
        title="<b>Confusion Matrix (Synthetic Validation Data)</b>"
    )
    
    fig_cm.update_layout(
        xaxis_title="Predicted Class",
        yaxis_title="Ground Truth Class",
        paper_bgcolor="rgba(15, 23, 42, 0.8)",
        plot_bgcolor="rgba(15, 23, 42, 0.8)",
        font=dict(color="#E0E6ED"),
        margin=dict(l=40, r=40, t=50, b=40),
        height=380
    )
    
    return rf, metrics, fig_cm, feature_cols
