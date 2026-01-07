"""
Visualization utilities for HUD and overlay rendering
"""

import cv2
import numpy as np
from config import DISPLAY_CONFIG


def draw_hud(image, warnings, info, fps=None):
    """
    Draw Head-Up Display (HUD) on the image (Simplified - NO LANE DETECTION)
    
    Args:
        image: Input frame
        warnings: List of warning messages
        info: Dictionary with info data (traffic_light, speed_limit, nearest_objects)
        fps: FPS value to display
        
    Returns:
        Image with HUD overlay
    """
    overlay = image.copy()
    height, width = image.shape[:2]
    
    # Draw semi-transparent overlay (top-left)
    hud_width = 350
    hud_height = 180
    cv2.rectangle(overlay, (10, 10), (hud_width, hud_height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, DISPLAY_CONFIG["hud_alpha"], image, 1 - DISPLAY_CONFIG["hud_alpha"], 0, image)
    
    y_offset = 35
    font = cv2.FONT_HERSHEY_SIMPLEX
    
    # Display FPS
    if fps is not None and DISPLAY_CONFIG["show_fps"]:
        cv2.putText(image, f"FPS: {fps:.1f}", (20, y_offset), 
                   font, DISPLAY_CONFIG["font_scale"], (255, 255, 255), 
                   DISPLAY_CONFIG["font_thickness"])
        y_offset += 30
    elif DISPLAY_CONFIG["show_fps"]:
        cv2.putText(image, "FPS: --", (20, y_offset), 
                   font, DISPLAY_CONFIG["font_scale"], (255, 255, 255), 
                   DISPLAY_CONFIG["font_thickness"])
        y_offset += 30
    
    # Display Traffic Light State
    if info and "traffic_light" in info:
        light_state = info["traffic_light"]
        if light_state:
            # Color coding for light state
            if light_state.upper() == "RED":
                color = (0, 0, 255)  # Red
            elif light_state.upper() == "YELLOW":
                color = (0, 255, 255)  # Yellow
            elif light_state.upper() == "GREEN":
                color = (0, 255, 0)  # Green
            else:
                color = (128, 128, 128)  # Gray for UNKNOWN
            
            cv2.putText(image, f"Traffic Light: {light_state}", (20, y_offset),
                       font, DISPLAY_CONFIG["font_scale"] * 0.8,
                       color,
                       DISPLAY_CONFIG["font_thickness"])
        else:
            cv2.putText(image, "Traffic Light: None", (20, y_offset),
                       font, DISPLAY_CONFIG["font_scale"] * 0.8,
                       (128, 128, 128),
                       DISPLAY_CONFIG["font_thickness"])
        y_offset += 30
    
    # Display Speed Limit
    if info and "speed_limit" in info:
        speed_limit = info["speed_limit"]
        if speed_limit:
            cv2.putText(image, f"Speed Limit: {speed_limit}", (20, y_offset),
                       font, DISPLAY_CONFIG["font_scale"] * 0.8,
                       DISPLAY_CONFIG["info_color"],
                       DISPLAY_CONFIG["font_thickness"])
        else:
            cv2.putText(image, "Speed Limit: None", (20, y_offset),
                       font, DISPLAY_CONFIG["font_scale"] * 0.8,
                       (128, 128, 128),
                       DISPLAY_CONFIG["font_thickness"])
        y_offset += 30
    
    # Display Nearest Objects Count
    if info and "nearest_objects" in info:
        nearest = info["nearest_objects"]
        objects_text = f"Nearest Objects: Cars:{nearest.get('cars', 0)} Ped:{nearest.get('pedestrians', 0)} Bike:{nearest.get('bicycles', 0)}"
        cv2.putText(image, objects_text, (20, y_offset),
                   font, DISPLAY_CONFIG["font_scale"] * 0.7,
                   DISPLAY_CONFIG["info_color"],
                   DISPLAY_CONFIG["font_thickness"] - 1)
    
    # Display warnings (large, prominent, centered or bottom-center)
    if DISPLAY_CONFIG["show_warnings"] and warnings:
        warning_y = height - 100  # Bottom of screen
        for i, warning in enumerate(warnings):
            # Large, bold warning text
            text_size, _ = cv2.getTextSize(warning, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)
            text_x = (width - text_size[0]) // 2  # Centered
            
            # Draw background for better visibility
            cv2.rectangle(image, 
                         (text_x - 10, warning_y - text_size[1] - 10),
                         (text_x + text_size[0] + 10, warning_y + 10),
                         (0, 0, 0), -1)
            
            cv2.putText(image, warning, (text_x, warning_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                       DISPLAY_CONFIG["warning_color"], 3)
            warning_y += 50
    
    return image


def draw_lanes(image, lanes, color=(0, 255, 0), thickness=5):
    """
    Draw detected lanes on the image
    
    Args:
        image: Input frame
        lanes: List of lane lines (x1, y1, x2, y2)
        color: Line color (BGR)
        thickness: Line thickness
        
    Returns:
        Image with lane lines drawn
    """
    if lanes is None:
        return image
    
    for lane in lanes:
        if lane is not None and len(lane) == 4:
            cv2.line(image, (int(lane[0]), int(lane[1])), 
                    (int(lane[2]), int(lane[3])), color, thickness)
    
    return image


def draw_lane_lines_hough(image, lane_info, config=None):
    """
    Hough-based lane detector için çizim fonksiyonu.
    Görsel referansına göre: Her iki şerit çizgisi MAVİ ve kalın.
    
    Args:
        image: Input frame
        lane_info: LaneInfo object (from lane_detector_hough)
        config: Visualization config (opsiyonel)
        
    Returns:
        Image with lane lines drawn
    """
    if not lane_info.detected:
        return image
    
    # Config yoksa varsayılan (görsel referansına göre: mavi ve kalın)
    if config is None:
        config = {
            'left_color': (255, 0, 0),    # Mavi (BGR)
            'right_color': (255, 0, 0),   # Mavi (BGR)
            'center_color': (0, 255, 0),  # Yeşil (kullanılmıyor)
            'line_thickness': 12,          # Kalın çizgiler
            'show_center': False          # Merkez çizgi yok
        }
    
    # Sol şerit çiz (MAVİ)
    if lane_info.left_line is not None:
        (x1, y1), (x2, y2) = lane_info.left_line
        cv2.line(image, (x1, y1), (x2, y2), 
                config.get('left_color', (255, 0, 0)), 
                config.get('line_thickness', 12))
    
    # Sağ şerit çiz (MAVİ)
    if lane_info.right_line is not None:
        (x1, y1), (x2, y2) = lane_info.right_line
        cv2.line(image, (x1, y1), (x2, y2), 
                config.get('right_color', (255, 0, 0)), 
                config.get('line_thickness', 12))
    
    # Merkez çizgi çiz (opsiyonel, varsayılan kapalı)
    if config.get('show_center', False) and lane_info.center_line is not None:
        (x1, y1), (x2, y2) = lane_info.center_line
        cv2.line(image, (x1, y1), (x2, y2), 
                config.get('center_color', (0, 255, 0)), 
                config.get('line_thickness', 12) // 2)
    
    # Confidence göster (debug için)
    if config.get('show_debug', False):
        cv2.putText(image, f"Lane Conf: {lane_info.confidence:.2f}", 
                   (10, image.shape[0] - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    return image


def draw_detections(image, detections, color=(255, 0, 0), thickness=2):
    """
    Draw object detection bounding boxes and labels
    
    Args:
        image: Input frame
        detections: List of detections with format [x1, y1, x2, y2, class, confidence]
        color: Box color (BGR)
        thickness: Box thickness
        
    Returns:
        Image with bounding boxes drawn
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    
    for det in detections:
        x1, y1, x2, y2, cls, conf = det
        
        # Draw bounding box
        cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), 
                     color, thickness)
        
        # Draw label with confidence
        label = f"{cls} {conf:.2f}"
        label_size, _ = cv2.getTextSize(label, font, 0.5, 1)
        cv2.rectangle(image, (int(x1), int(y1) - label_size[1] - 5),
                     (int(x1) + label_size[0], int(y1)), color, -1)
        cv2.putText(image, label, (int(x1), int(y1) - 5),
                   font, 0.5, (255, 255, 255), 1)
    
    return image

