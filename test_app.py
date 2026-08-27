"""
AquaMiner-Sense - Automated Unit & Integration Test Suite
Verifies all modules run without errors:
1. Synthetic survey data generation
2. Vision module procedural image rendering & CV feature extraction
3. Multispectral model & feature calculations
4. Magnetometer model & anomaly calculations
5. Sensor fusion MPS & confidence calculation
6. Adaptive rescan state transition & score delta
7. Machine Learning Random Forest training & evaluation
8. Plotly 2D prospectivity map creation
"""

import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def run_all_tests():
    print("=" * 60)
    print("RUNNING AQUAMINER-SENSE AUTOMATED ACCEPTANCE TEST SUITE")
    print("=" * 60)
    
    # Test 1: Data Generator
    print("\n[TEST 1/8] Data Generator Module...")
    from src.data_generator import generate_synthetic_survey, save_synthetic_data
    df = generate_synthetic_survey(grid_size=20, seed=42)
    assert len(df) == 400, f"Expected 400 survey points, got {len(df)}"
    save_synthetic_data(df, "data/sensor_data.csv")
    print(f"[OK] Generated {len(df)} survey points successfully.")
    
    # Test 2: Vision Model
    print("\n[TEST 2/8] Vision Component & CV Feature Extractor...")
    from src.vision_model import generate_procedural_seabed_image, extract_computer_vision_features
    target_row = df.iloc[0].to_dict()
    pil_img = generate_procedural_seabed_image(target_row["ground_truth_class"], target_row["visual_score"])
    cv_feats = extract_computer_vision_features(pil_img)
    assert "detected_object_count" in cv_feats, "CV feature extraction failed"
    print(f"[OK] Procedural image generated & extracted {cv_feats['detected_object_count']} objects.")
    
    # Test 3: Spectral Model
    print("\n[TEST 3/8] Multispectral Sensor Model...")
    from src.spectral_model import extract_spectral_features, plot_spectral_signature_plotly
    spec_feats = extract_spectral_features(target_row)
    fig_spec = plot_spectral_signature_plotly(target_row)
    assert "nir_blue_ratio" in spec_feats, "Spectral feature extraction failed"
    print(f"[OK] Spectral features computed: NIR/Blue ratio = {spec_feats['nir_blue_ratio']}.")
    
    # Test 4: Magnetic Model
    print("\n[TEST 4/8] Magnetometer Anomaly Model...")
    from src.magnetic_model import compute_magnetic_features, plot_magnetic_profile_plotly
    mag_feats = compute_magnetic_features(target_row)
    fig_mag = plot_magnetic_profile_plotly(target_row)
    assert "magnetic_anomaly_uT" in mag_feats, "Magnetic feature extraction failed"
    print(f"[OK] Magnetic anomaly computed: Delta B = {mag_feats['magnetic_anomaly_uT']} uT.")
    
    # Test 5: Sensor Fusion
    print("\n[TEST 5/8] Central Sensor Fusion Engine...")
    from src.sensor_fusion import batch_fuse_survey_data, calculate_mps_and_confidence
    df_fused = batch_fuse_survey_data(df)
    assert "MPS" in df_fused.columns, "MPS column missing after fusion"
    assert "confidence" in df_fused.columns, "Confidence column missing after fusion"
    print(f"[OK] Sensor fusion applied across 400 grid cells. Max MPS: {df_fused['MPS'].max()}.")
    
    # Test 6: Adaptive Rescan
    print("\n[TEST 6/8] Adaptive Rescan Engine...")
    from src.adaptive_rescan import perform_adaptive_rescan
    # Find Target #07
    t07_row = df_fused[df_fused["target_id"] == "TARGET #07"].iloc[0].to_dict()
    rescanned_row, delta = perform_adaptive_rescan(t07_row)
    print(f"[OK] Target #07 Rescan: MPS {delta['initial_mps']} -> {delta['rescanned_mps']} (+{delta['mps_delta']}) | Confidence {delta['initial_confidence']}% -> {delta['rescanned_confidence']}% (+{delta['confidence_delta']}%)")
    assert delta["rescanned_confidence"] >= delta["initial_confidence"], "Rescan confidence should increase"
    
    # Test 7: Machine Learning Classifier
    print("\n[TEST 7/8] Random Forest Classifier Pipeline...")
    from src.preprocessing import train_and_evaluate_rf_model
    rf_model, metrics, fig_cm, feat_names = train_and_evaluate_rf_model(df_fused)
    print(f"[OK] RF Classifier Accuracy: {metrics['accuracy']}% | F1-score: {metrics['f1_score']}%.")
    assert metrics["accuracy"] > 70.0, "Model accuracy lower than expected on synthetic data"
    
    # Test 8: Plotly 2D Map Rendering
    print("\n[TEST 8/8] Plotly 2D Heatmap Renderer...")
    from src.mapping import create_prospectivity_map_plotly
    fig_map = create_prospectivity_map_plotly(df_fused, selected_target_id="TARGET #07")
    assert fig_map is not None, "Plotly map figure is None"
    print("[OK] 2D Seabed Heatmap rendered successfully.")
    
    print("\n" + "=" * 60)
    print("ALL 8 ACCEPTANCE TESTS PASSED SUCCESSFULLY! PROTOTYPE READY.")
    print("=" * 60)

if __name__ == "__main__":
    run_all_tests()
