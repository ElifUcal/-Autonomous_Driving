"""
Visualization utilities for HUD and overlay rendering
"""

import cv2
import numpy as np
from config import DISPLAY_CONFIG


def draw_hud(image, warnings, info, fps=None):
    """
    Draw Head-Up Display (HUD) on the image
    
    Args:
        image: Input frame
        warnings: List of warning messages
        info: Dictionary with info data (lane_offset, speed_limit, etc.)
        fps: FPS value to display
        
    Returns:
        Image with HUD overlay
    """
    overlay = image.copy()
    height, width = image.shape[:2]
    
    # Draw semi-transparent overlay
    cv2.rectangle(overlay, (10, 10), (width - 10, 150), (0, 0, 0), -1)
    cv2.addWeighted(overlay, DISPLAY_CONFIG["hud_alpha"], image, 1 - DISPLAY_CONFIG["hud_alpha"], 0, image)
    
    y_offset = 30
    font = cv2.FONT_HERSHEY_SIMPLEX
    
    # Display FPS
    if fps is not None and DISPLAY_CONFIG["show_fps"]:
        cv2.putText(image, f"FPS: {fps:.1f}", (20, y_offset), 
                   font, DISPLAY_CONFIG["font_scale"], (255, 255, 255), 
                   DISPLAY_CONFIG["font_thickness"])
        y_offset += 30
    
    # Display warnings
    if DISPLAY_CONFIG["show_warnings"] and warnings:
        for warning in warnings:
            cv2.putText(image, f"WARNING: {warning}", (20, y_offset),
                       font, DISPLAY_CONFIG["font_scale"], 
                       DISPLAY_CONFIG["warning_color"], 
                       DISPLAY_CONFIG["font_thickness"])
            y_offset += 30
    
    # Display info
    if info:
        info_text = []
        if "lane_offset" in info:
            info_text.append(f"Lane Offset: {info['lane_offset']:.1f} px")
        if "speed_limit" in info:
            info_text.append(f"Speed Limit: {info['speed_limit']} km/h")
        if "traffic_light" in info:
            info_text.append(f"Traffic Light: {info['traffic_light']}")
        
        for text in info_text:
            cv2.putText(image, text, (20, y_offset),
                       font, DISPLAY_CONFIG["font_scale"] * 0.8,
                       DISPLAY_CONFIG["info_color"],
                       DISPLAY_CONFIG["font_thickness"])
            y_offset += 25
    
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

