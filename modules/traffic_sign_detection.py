"""
Module 2: Traffic Sign and Traffic Light Recognition
Uses YOLOv8 for real-time traffic sign and traffic light detection
"""

import cv2
import numpy as np
from ultralytics import YOLO
from config import TRAFFIC_SIGN_CONFIG, OBJECT_DETECTION_CONFIG


class TrafficSignDetector:
    """
    Traffic Sign and Traffic Light Detection using YOLOv8
    Can be extended with custom trained models for better accuracy
    """
    
    def __init__(self, model_path=None):
        """
        Initialize traffic sign detector
        
        Args:
            model_path: Path to custom YOLO model (if None, uses default YOLOv8)
        """
        if model_path is None:
            model_path = OBJECT_DETECTION_CONFIG["model_name"]
        
        try:
            self.model = YOLO(model_path)
        except Exception as e:
            print(f"Warning: Could not load model {model_path}. Using default YOLOv8n.")
            self.model = YOLO("yolov8n.pt")
        
        # Traffic sign mapping (COCO classes that can represent traffic signs)
        # Note: For production, train custom model on GTSRB or LISA datasets
        self.sign_classes = {
            "stop_sign": 11,  # Adjust based on dataset
            "parking_meter": 13,
            "traffic_light": 9,
        }
        
        # Traffic light states (will be inferred from bounding box position/color)
        self.traffic_light_states = ["red", "yellow", "green", "unknown"]
        
        self.confidence_threshold = TRAFFIC_SIGN_CONFIG["confidence_threshold"]
    
    def process_frame(self, frame):
        """
        Detect traffic signs and traffic lights in the frame
        
        Args:
            frame: Input BGR frame
            
        Returns:
            result_frame: Frame with detected signs/lights annotated
            sign_info: Dictionary with detected signs information
        """
        # Run YOLO inference
        results = self.model(frame, conf=self.confidence_threshold, verbose=False)
        
        detections = []
        sign_info = {
            "signs": [],
            "traffic_lights": [],
            "speed_limit": None,
            "stop_sign": False,
            "yield_sign": False,
            "no_entry": False,
            "traffic_light_state": None
        }
        
        # Parse YOLO results
        if len(results) > 0 and results[0].boxes is not None:
            boxes = results[0].boxes
            
            for i in range(len(boxes)):
                # Get box coordinates
                x1, y1, x2, y2 = boxes.xyxy[i].cpu().numpy()
                confidence = float(boxes.conf[i].cpu().numpy())
                cls = int(boxes.cls[i].cpu().numpy())
                
                # Get class name
                class_name = self.model.names[cls]
                
                # Check if it's a relevant traffic sign or traffic light
                detection_type = self._classify_detection(cls, class_name, frame, x1, y1, x2, y2)
                
                if detection_type:
                    detections.append({
                        "bbox": [x1, y1, x2, y2],
                        "class": class_name,
                        "class_id": cls,
                        "confidence": confidence,
                        "type": detection_type
                    })
                    
                    # Update sign_info
                    if detection_type == "traffic_light":
                        light_state = self._detect_traffic_light_state(
                            frame, x1, y1, x2, y2)
                        sign_info["traffic_lights"].append({
                            "state": light_state,
                            "confidence": confidence,
                            "bbox": [x1, y1, x2, y2]
                        })
                        sign_info["traffic_light_state"] = light_state
                    elif detection_type == "stop_sign":
                        sign_info["stop_sign"] = True
                        sign_info["signs"].append("Stop")
                    elif detection_type == "speed_limit":
                        # In real implementation, use OCR to read speed limit number
                        sign_info["speed_limit"] = 50  # Default/placeholder
                        sign_info["signs"].append("Speed Limit")
        
        # Draw detections on frame
        result_frame = self._draw_detections(frame, detections)
        
        return result_frame, sign_info
    
    def _classify_detection(self, class_id, class_name, frame, x1, y1, x2, y2):
        """
        Classify detection as traffic sign or traffic light type
        
        Args:
            class_id: YOLO class ID
            class_name: YOLO class name
            frame: Input frame (for additional analysis)
            x1, y1, x2, y2: Bounding box coordinates
            
        Returns:
            Detection type string or None
        """
        # Traffic light detection (class 9 in COCO)
        if class_id == 9 or "traffic" in class_name.lower() or "light" in class_name.lower():
            return "traffic_light"
        
        # Stop sign (class 11 in some datasets)
        if class_id == 11 or "stop" in class_name.lower():
            return "stop_sign"
        
        # Speed limit signs (would need custom model or OCR)
        # For now, we'll use heuristics
        if "sign" in class_name.lower():
            # Additional check: red octagon shape suggests stop sign
            bbox_area = (x2 - x1) * (y2 - y1)
            aspect_ratio = (x2 - x1) / (y2 - y1) if (y2 - y1) > 0 else 1
            
            if 0.8 < aspect_ratio < 1.2:  # Approximately square
                # Could be stop sign or speed limit
                return "speed_limit"  # Placeholder
        
        return None
    
    def _detect_traffic_light_state(self, frame, x1, y1, x2, y2):
        """
        Detect traffic light state (red/yellow/green) from bounding box
        
        Args:
            frame: Input frame
            x1, y1, x2, y2: Bounding box coordinates
            
        Returns:
            State string: "red", "yellow", "green", or "unknown"
        """
        # Extract ROI
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        roi = frame[max(0, y1):min(frame.shape[0], y2), 
                   max(0, x1):min(frame.shape[1], x2)]
        
        if roi.size == 0:
            return "unknown"
        
        # Convert to HSV for color detection
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        
        # Define color ranges (HSV)
        # Red (wraps around in HSV, need two ranges)
        red_lower1 = np.array([0, 100, 100])
        red_upper1 = np.array([10, 255, 255])
        red_lower2 = np.array([170, 100, 100])
        red_upper2 = np.array([180, 255, 255])
        
        red_mask1 = cv2.inRange(hsv, red_lower1, red_upper1)
        red_mask2 = cv2.inRange(hsv, red_lower2, red_upper2)
        red_mask = cv2.bitwise_or(red_mask1, red_mask2)
        red_pixels = np.sum(red_mask > 0)
        
        # Yellow
        yellow_lower = np.array([20, 100, 100])
        yellow_upper = np.array([30, 255, 255])
        yellow_mask = cv2.inRange(hsv, yellow_lower, yellow_upper)
        yellow_pixels = np.sum(yellow_mask > 0)
        
        # Green
        green_lower = np.array([40, 100, 100])
        green_upper = np.array([80, 255, 255])
        green_mask = cv2.inRange(hsv, green_lower, green_upper)
        green_pixels = np.sum(green_mask > 0)
        
        # Determine state based on dominant color
        total_pixels = roi.shape[0] * roi.shape[1]
        if total_pixels == 0:
            return "unknown"
        
        red_ratio = red_pixels / total_pixels
        yellow_ratio = yellow_pixels / total_pixels
        green_ratio = green_pixels / total_pixels
        
        threshold = 0.1  # Minimum color coverage ratio
        
        if red_ratio > threshold and red_ratio > yellow_ratio and red_ratio > green_ratio:
            return "red"
        elif yellow_ratio > threshold and yellow_ratio > green_ratio:
            return "yellow"
        elif green_ratio > threshold:
            return "green"
        else:
            return "unknown"
    
    def _draw_detections(self, frame, detections):
        """
        Draw detected traffic signs and lights on frame
        
        Args:
            frame: Input frame
            detections: List of detection dictionaries
            
        Returns:
            result: Frame with annotations
        """
        result = frame.copy()
        font = cv2.FONT_HERSHEY_SIMPLEX
        
        for det in detections:
            x1, y1, x2, y2 = [int(c) for c in det["bbox"]]
            class_name = det["class"]
            conf = det["confidence"]
            det_type = det["type"]
            
            # Choose color based on detection type
            if det_type == "traffic_light":
                # Color will be determined by state
                color = (0, 255, 255)  # Yellow default
            elif det_type == "stop_sign":
                color = (0, 0, 255)  # Red
            else:
                color = (255, 255, 0)  # Cyan
            
            # Draw bounding box
            cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)
            
            # Draw label
            label = f"{det_type}: {conf:.2f}"
            label_size, _ = cv2.getTextSize(label, font, 0.6, 2)
            cv2.rectangle(result, (x1, y1 - label_size[1] - 10),
                         (x1 + label_size[0], y1), color, -1)
            cv2.putText(result, label, (x1, y1 - 5),
                       font, 0.6, (255, 255, 255), 2)
        
        return result

