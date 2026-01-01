"""
Test script for single frame processing
Useful for debugging and testing individual modules
"""

import cv2
import numpy as np
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from modules.lane_detection import LaneDetector
from modules.traffic_sign_detection import TrafficSignDetector
from modules.object_detection import ObjectDetector
from modules.decision_engine import DecisionEngine
from utils.visualization import draw_hud


def test_single_frame(image_path):
    """
    Test all modules on a single image
    
    Args:
        image_path: Path to test image
    """
    if not os.path.exists(image_path):
        print(f"Error: Image not found: {image_path}")
        return
    
    # Read image
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"Error: Could not read image: {image_path}")
        return
    
    print("Testing ADAS modules on single frame...")
    print(f"Image size: {frame.shape[1]}x{frame.shape[0]}\n")
    
    # Initialize modules
    print("Initializing modules...")
    lane_detector = LaneDetector()
    traffic_sign_detector = TrafficSignDetector()
    object_detector = ObjectDetector()
    decision_engine = DecisionEngine()
    print("Modules initialized.\n")
    
    # Test Module 1: Lane Detection
    print("=" * 50)
    print("Testing Module 1: Lane Detection")
    print("=" * 50)
    lane_frame, lane_info = lane_detector.process_frame(frame.copy())
    print(f"Lane offset: {lane_info.get('offset', 0):.1f} px")
    print(f"Lane departure: {lane_info.get('departure', False)}")
    print("✓ Lane detection completed\n")
    
    # Test Module 2: Traffic Sign Detection
    print("=" * 50)
    print("Testing Module 2: Traffic Sign Detection")
    print("=" * 50)
    sign_frame, sign_info = traffic_sign_detector.process_frame(frame.copy())
    print(f"Detected signs: {sign_info.get('signs', [])}")
    print(f"Traffic light state: {sign_info.get('traffic_light_state', 'None')}")
    print(f"Stop sign detected: {sign_info.get('stop_sign', False)}")
    print("✓ Traffic sign detection completed\n")
    
    # Test Module 3: Object Detection
    print("=" * 50)
    print("Testing Module 3: Object Detection")
    print("=" * 50)
    detection_frame, detection_info = object_detector.process_frame(frame.copy())
    print(f"Vehicles detected: {len(detection_info.get('vehicles', []))}")
    print(f"Pedestrians detected: {len(detection_info.get('pedestrians', []))}")
    print(f"Bicycles detected: {len(detection_info.get('bicycles', []))}")
    if detection_info.get('closest_vehicle'):
        closest = detection_info['closest_vehicle']
        print(f"Closest vehicle distance: {closest['distance']:.1f} m")
    print("✓ Object detection completed\n")
    
    # Test Decision Engine
    print("=" * 50)
    print("Testing Decision Engine")
    print("=" * 50)
    warnings, info = decision_engine.process(lane_info, sign_info, detection_info)
    print(f"Warnings generated: {len(warnings)}")
    for warning in warnings:
        print(f"  - {warning}")
    print("✓ Decision engine completed\n")
    
    # Combine all visualizations
    print("=" * 50)
    print("Creating combined visualization...")
    print("=" * 50)
    
    processed_frame = frame.copy()
    
    # Overlay lanes
    if lane_frame is not None:
        lane_mask = np.any(lane_frame != frame, axis=2)
        processed_frame[lane_mask] = lane_frame[lane_mask]
    
    # Overlay signs
    if sign_frame is not None:
        sign_mask = np.any(sign_frame != frame, axis=2)
        processed_frame[sign_mask] = sign_frame[sign_mask]
    
    # Overlay detections
    if detection_frame is not None:
        det_mask = np.any(detection_frame != frame, axis=2)
        processed_frame[det_mask] = detection_frame[det_mask]
    
    # Draw HUD
    processed_frame = draw_hud(processed_frame, warnings, info)
    
    # Save output
    output_path = "output/test_result.jpg"
    os.makedirs("output", exist_ok=True)
    cv2.imwrite(output_path, processed_frame)
    print(f"✓ Output saved to: {output_path}\n")
    
    # Display result
    print("Displaying result. Press any key to close...")
    cv2.imshow("ADAS System - Single Frame Test", processed_frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    print("\n" + "=" * 50)
    print("Test completed successfully!")
    print("=" * 50)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Test ADAS modules on a single image')
    parser.add_argument('--image', type=str, required=True, help='Path to test image')
    
    args = parser.parse_args()
    test_single_frame(args.image)

