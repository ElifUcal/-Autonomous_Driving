"""
Configuration file for Autonomous Vehicle Vision and Driving Support System
"""

import numpy as np

# Paths
VIDEO_PATH = "data/test_video.mp4"  # Input video path
OUTPUT_PATH = "output/"  # Output directory
MODELS_PATH = "models/"  # Pre-trained models directory

# Lane Detection Parameters
LANE_CONFIG = {
    "canny_low": 50,
    "canny_high": 150,
    "hough_rho": 1,
    "hough_theta": np.pi / 180,
    "hough_threshold": 15,
    "min_line_length": 40,
    "max_line_gap": 20,
    "perspective_src": np.float32([[200, 720], [580, 460], [700, 460], [1100, 720]]),
    "perspective_dst": np.float32([[300, 720], [300, 0], [980, 0], [980, 720]])
    ,
    # IMPORTANT: perspective_* points are defined for this base resolution.
    # They will be auto-scaled to the current frame size at runtime.
    "perspective_base_size": (1280, 720),
    # Sliding-window + polyfit lane parameters
    "use_sliding_window": True,
    "roi_y_start": 0.55,  # use lower part of image
    "margin": 90,         # window half-width
    "minpix": 50,         # pixels to recenter window
    "nwindows": 9,
    "ema_alpha": 0.2,     # temporal smoothing for polynomial coefficients
    "use_kalman": False,  # True: use Kalman filter (more stable, slower), False: use EMA (faster)
    "xm_per_pix": 3.7 / 700,  # meters per pixel in x (approx)
    "ym_per_pix": 30 / 720,   # meters per pixel in y (approx)
    # Drawing controls (overlay removal requirement)
    "draw_lane_fill": False,
    "draw_center_line": False,
    "lane_color": (255, 255, 255),  # white
    "lane_thickness": 6,
}

# Object Detection Parameters
OBJECT_DETECTION_CONFIG = {
    "model_name": "yolov8n.pt",  # YOLOv8 nano for faster inference
    "confidence_threshold": 0.5,
    "iou_threshold": 0.45,
    "classes": [0, 1, 2, 3, 5, 7],  # person, bicycle, car, motorcycle, bus, truck
    "infer_every": 2,   # speed mode: run YOLO every N frames, reuse last detections in between
    "imgsz": 640,
}

# Traffic Sign Detection Parameters
TRAFFIC_SIGN_CONFIG = {
    "enabled": True,
    "confidence": 0.5,
    "custom_model_path": "models/best.pt",
}
# Decision Engine Parameters
DECISION_CONFIG = {
    "safe_distance_ratio": 0.15,  # Minimum distance ratio (bbox height / frame height)
    "lane_departure_threshold": 50,  # Pixels from lane center
    "warning_cooldown": 30  # Frames between same warnings
}

# Display Settings
DISPLAY_CONFIG = {
    "show_fps": True,
    "show_warnings": True,
    "hud_alpha": 0.7,
    "warning_color": (0, 0, 255),  # Red
    "info_color": (0, 255, 0),  # Green
    "font_scale": 0.7,
    "font_thickness": 2
}
