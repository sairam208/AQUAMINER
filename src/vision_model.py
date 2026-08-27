"""
AquaMiner-Sense - Vision Component & Procedural Seabed Image Analysis
Generates procedural synthetic seabed images corresponding to survey grid points
and extracts Computer Vision features (nodule object count, area coverage, texture contrast).

DISCLAIMER: SIMULATED SENSOR DATA – SOFTWARE PROOF OF CONCEPT
"""

import os
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFilter
from typing import Tuple, Dict, Any


def generate_procedural_seabed_image(
    ground_truth_class: str,
    visual_score: float,
    seed: int = 42,
    img_size: Tuple[int, int] = (400, 400)
) -> Image.Image:
    """
    Procedurally synthesize a realistic RGB seabed image based on target mineral class.
    
    Args:
        ground_truth_class: Synthetic deposit type.
        visual_score: Visual prospectivity score (0.0 - 1.0).
        seed: Random seed for procedural generation.
        img_size: (width, height) of output image.
        
    Returns:
        PIL.Image in RGB format.
    """
    np.random.seed(seed)
    w, h = img_size
    
    # 1. Base oceanic sediment mud background (deep blue-grey/brown abyssal silt)
    base_color = np.array([45, 55, 50], dtype=np.uint8)  # Deep ocean silt RGB
    noise = np.random.normal(0, 12, (h, w, 3)).astype(np.float32)
    img_array = np.clip(base_color + noise, 0, 255).astype(np.uint8)
    
    img = Image.fromarray(img_array)
    draw = ImageDraw.Draw(img)
    
    if ground_truth_class == "Polymetallic Nodule Zone":
        # Draw dark rounded/potato-shaped manganese nodules
        num_objects = int(15 + visual_score * 45)
        for _ in range(num_objects):
            cx = np.random.randint(20, w - 20)
            cy = np.random.randint(20, h - 20)
            rx = np.random.randint(12, 35)
            ry = np.random.randint(10, 30)
            
            # Dark metallic nodule color (very dark brownish grey/black)
            nodule_color = (
                np.random.randint(15, 35),
                np.random.randint(15, 30),
                np.random.randint(15, 28)
            )
            
            # Draw irregular nodule shape
            bbox = [cx - rx, cy - ry, cx + rx, cy + ry]
            draw.ellipse(bbox, fill=nodule_color, outline=(60, 60, 50))
            
            # Add subtle metallic highlight bump
            draw.ellipse([cx - rx//2, cy - ry//2, cx, cy], fill=(50, 55, 50))
            
    elif ground_truth_class == "Cobalt-Rich Crust Zone":
        # Draw craggy seamount rock/crust outcrops with dark manganese plating
        num_objects = int(5 + visual_score * 15)
        for _ in range(num_objects):
            pts = []
            cx = np.random.randint(30, w - 30)
            cy = np.random.randint(30, h - 30)
            n_verts = np.random.randint(5, 9)
            rad = np.random.randint(25, 75)
            for i in range(n_verts):
                angle = i * (2 * np.pi / n_verts)
                r = rad + np.random.randint(-15, 15)
                pts.append((cx + int(r * np.cos(angle)), cy + int(r * np.sin(angle))))
            
            crust_color = (
                np.random.randint(20, 45),
                np.random.randint(25, 40),
                np.random.randint(20, 35)
            )
            draw.polygon(pts, fill=crust_color, outline=(80, 75, 60))
            
    elif ground_truth_class == "Hydrothermal Sulphide Anomaly":
        # Draw rusty-red / brassy mineral vent structure with turbidity plume effect
        cx, cy = w // 2, h // 2
        # Vent chimney base
        pts = [(cx - 40, cy + 120), (cx - 20, cy - 60), (cx + 20, cy - 60), (cx + 40, cy + 120)]
        draw.polygon(pts, fill=(70, 40, 20), outline=(120, 80, 30))
        
        # Chalcopyrite / Pyrite brassy orange-gold speckles
        for _ in range(80):
            sx = np.random.randint(cx - 50, cx + 50)
            sy = np.random.randint(cy - 70, cy + 120)
            draw.ellipse([sx, sy, sx + 4, sy + 4], fill=(180, 130, 40))
            
    elif ground_truth_class == "REE Sediment Anomaly":
        # Fine reddish-brown REE-rich mud with subtle color mottling
        for _ in range(120):
            rx = np.random.randint(10, w - 10)
            ry = np.random.randint(10, h - 10)
            rad = np.random.randint(15, 40)
            draw.ellipse([rx - rad, ry - rad, rx + rad, ry + rad], fill=(55, 42, 35))
            
    else:
        # Normal Sediment: Smooth muddy background with minor worm burrows / tracks
        for _ in range(8):
            bx = np.random.randint(20, w - 20)
            by = np.random.randint(20, h - 20)
            draw.line([bx, by, bx + np.random.randint(-40, 40), by + np.random.randint(-40, 40)], fill=(35, 45, 40), width=2)
            
    # Apply soft underwater optical scattering blur
    img = img.filter(ImageFilter.GaussianBlur(radius=1.2))
    return img


def extract_computer_vision_features(pil_img: Image.Image) -> Dict[str, Any]:
    """
    Extract computer vision features from seabed image using OpenCV contour & texture analysis.
    Mimics light object detection / instance segmentation pipeline.
    
    Returns:
        Dict containing detected object count, area coverage %, contrast score, and derived visual score.
    """
    img_np = np.array(pil_img)
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    
    # 1. Texture contrast (Standard deviation of pixel intensities)
    texture_std = float(np.std(gray))
    
    # 2. Otsu adaptive thresholding to segment nodules/rock features
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # 3. Contour analysis
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    valid_contours = [c for c in contours if 50 < cv2.contourArea(c) < 30000]
    object_count = len(valid_contours)
    
    total_area = float(gray.shape[0] * gray.shape[1])
    nodule_area = float(sum(cv2.contourArea(c) for c in valid_contours))
    area_coverage_pct = round((nodule_area / total_area) * 100.0, 2)
    
    # 4. Computed visual prospectivity score from CV metrics
    calc_visual_score = float(np.clip(0.4 * (object_count / 30.0) + 0.4 * (area_coverage_pct / 40.0) + 0.2 * (texture_std / 25.0), 0.05, 0.98))
    
    return {
        "detected_object_count": object_count,
        "area_coverage_pct": area_coverage_pct,
        "texture_contrast_std": round(texture_std, 2),
        "cv_visual_score": round(calc_visual_score, 3)
    }
