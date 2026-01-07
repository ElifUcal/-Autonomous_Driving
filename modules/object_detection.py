"""
Module 3: Object Detection and Distance Estimation
Uses YOLOv8 for detecting vehicles, pedestrians, and bicycles
"""

import cv2
import numpy as np
from ultralytics import YOLO
from config import OBJECT_DETECTION_CONFIG

try:
    import torch
except Exception:
    torch = None


class ObjectDetector:
    """
    Object Detection using YOLOv8
    Detects vehicles, pedestrians, and bicycles with distance estimation
    """
    
    def __init__(self, model_path=None):
        """
        Initialize object detector
        
        Args:
            model_path: Path to YOLO model (default: yolov8n.pt)
        """
        if model_path is None:
            model_path = OBJECT_DETECTION_CONFIG["model_name"]
        
        try:
            self.model = YOLO(model_path)
        except Exception as e:
            print(f"Warning: Could not load model {model_path}. Using default YOLOv8n.")
            self.model = YOLO("yolov8n.pt")
        
        # COCO class IDs for relevant objects
        self.class_ids = {
            "person": 0,
            "bicycle": 1,
            "car": 2,
            "motorcycle": 3,
            "bus": 5,
            "truck": 7
        }
        
        # Class names mapping
        self.class_names = {v: k for k, v in self.class_ids.items()}
        
        self.confidence_threshold = OBJECT_DETECTION_CONFIG["confidence_threshold"]
        self.iou_threshold = OBJECT_DETECTION_CONFIG["iou_threshold"]
        self.target_classes = OBJECT_DETECTION_CONFIG["classes"]
        self.infer_every = int(OBJECT_DETECTION_CONFIG.get("infer_every", 1))
        self.imgsz = int(OBJECT_DETECTION_CONFIG.get("imgsz", 640))

        self.frame_idx = 0
        self.last_detections = []
        self.last_detection_info = None

        self.device = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"
        self.use_half = bool(self.device == "cuda")
        
        # Distance estimation parameters
        # These are approximations - real systems use stereo vision or LiDAR
        self.focal_length_estimate = 700  # Approximate focal length in pixels
        self.avg_car_height = 1.5  # Average car height in meters
    
    def process_frame(self, frame):
        """
        Detect objects in the frame and estimate distances
        
        Args:
            frame: Input BGR frame
            
        Returns:
            result_frame: Frame with detections annotated
            detection_info: Dictionary with detection information
        """
        self.frame_idx += 1
        height, width = frame.shape[:2]

        # Speed mode: skip inference and reuse last detections
        if self.infer_every > 1 and (self.frame_idx % self.infer_every != 0) and self.last_detection_info is not None:
            self._draw_detections_inplace(frame, self.last_detections)
            return frame, self.last_detection_info

        # Run YOLO inference
        results = self.model.predict(
            source=frame,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            classes=self.target_classes,
            imgsz=self.imgsz,
            device=self.device,
            half=self.use_half,
            verbose=False,
        )
        
        detections = []
        detection_info = {
            "vehicles": [],
            "pedestrians": [],
            "bicycles": [],
            "closest_vehicle": None,
            "closest_pedestrian": None,
            "warnings": []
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
                
                # Calculate distance estimate
                bbox_height = y2 - y1
                distance = self._estimate_distance(bbox_height, height, class_name)
                
                # Determine object type
                if cls == 0:  # Person
                    obj_type = "pedestrian"
                    detection_info["pedestrians"].append({
                        "bbox": [x1, y1, x2, y2],
                        "distance": distance,
                        "confidence": confidence
                    })
                elif cls in [1, 3]:  # Bicycle, Motorcycle
                    obj_type = "bicycle"
                    detection_info["bicycles"].append({
                        "bbox": [x1, y1, x2, y2],
                        "distance": distance,
                        "confidence": confidence
                    })
                elif cls in [2, 5, 7]:  # Car, Bus, Truck
                    obj_type = "vehicle"
                    detection_info["vehicles"].append({
                        "bbox": [x1, y1, x2, y2],
                        "distance": distance,
                        "confidence": confidence,
                        "class": class_name
                    })
                else:
                    obj_type = "other"
                
                detections.append({
                    "bbox": [x1, y1, x2, y2],
                    "class": class_name,
                    "class_id": cls,
                    "confidence": confidence,
                    "distance": distance,
                    "type": obj_type
                })
        
        # Find closest objects
        if detection_info["vehicles"]:
            detection_info["closest_vehicle"] = min(
                detection_info["vehicles"],
                key=lambda x: x["distance"]
            )
        
        if detection_info["pedestrians"]:
            detection_info["closest_pedestrian"] = min(
                detection_info["pedestrians"],
                key=lambda x: x["distance"]
            )
        
        # Generate warnings based on distance
        detection_info["warnings"] = self._generate_distance_warnings(detection_info)
        
        # Draw detections on frame (in-place)
        self._draw_detections_inplace(frame, detections)

        self.last_detections = detections
        self.last_detection_info = detection_info

        return frame, detection_info
    
    def _estimate_distance(self, bbox_height, frame_height, class_name):
        """
        Estimate distance to object based on bounding box height
        Uses simplified pinhole camera model: distance = (focal_length * real_height) / pixel_height
        
        Args:
            bbox_height: Height of bounding box in pixels
            frame_height: Total frame height in pixels
            class_name: Object class name
            
        Returns:
            Estimated distance in meters
        """
        # Approximate real-world heights (meters)
        real_heights = {
            "person": 1.7,
            "bicycle": 1.5,
            "car": 1.5,
            "motorcycle": 1.2,
            "bus": 3.0,
            "truck": 2.5
        }
        
        real_height = real_heights.get(class_name, 1.5)
        
        if bbox_height == 0:
            return float('inf')
        
        # Simplified distance estimation
        # distance = (focal_length * real_height) / (bbox_height / frame_height * sensor_height)
        # Simplified version: distance proportional to bbox_height
        distance_ratio = bbox_height / frame_height
        
        # Empirical formula (calibrated for typical dashcam setup)
        if distance_ratio > 0.3:  # Very close
            distance = 5 + (0.3 - distance_ratio) * 50
        elif distance_ratio > 0.1:  # Medium distance
            distance = 10 + (0.1 - distance_ratio) * 100
        else:  # Far
            distance = 20 + (0.1 - distance_ratio) * 200
        
        # Clamp to reasonable range
        distance = max(3, min(distance, 100))
        
        return distance
    
    def _generate_distance_warnings(self, detection_info):
        """
        Generate warnings based on detected objects and distances
        
        Args:
            detection_info: Dictionary with detection information
            
        Returns:
            List of warning strings
        """
        warnings = []
        
        # Check closest vehicle
        if detection_info["closest_vehicle"]:
            vehicle = detection_info["closest_vehicle"]
            if vehicle["distance"] < 15:  # Less than 15 meters
                warnings.append(f"Close vehicle ahead: {vehicle['distance']:.1f}m")
            elif vehicle["distance"] < 30:
                warnings.append(f"Vehicle ahead: {vehicle['distance']:.1f}m")
        
        # Check closest pedestrian
        if detection_info["closest_pedestrian"]:
            pedestrian = detection_info["closest_pedestrian"]
            if pedestrian["distance"] < 20:
                warnings.append(f"Pedestrian detected: {pedestrian['distance']:.1f}m")
        
        return warnings
    
    def _draw_detections_inplace(self, frame, detections):
        """
        Draw object detections with bounding boxes and labels
        
        Args:
            frame: Input frame
            detections: List of detection dictionaries
            
        Returns:
            result: Frame with annotations
        """
        font = cv2.FONT_HERSHEY_SIMPLEX
        
        for det in detections:
            x1, y1, x2, y2 = [int(c) for c in det["bbox"]]
            class_name = det["class"]
            conf = det["confidence"]
            distance = det["distance"]
            obj_type = det["type"]
            
            # Choose color based on object type
            colors = {
                "pedestrian": (255, 255, 255),  # White (sarı okunmuyor)
                "bicycle": (255, 165, 0),  # Orange
                "vehicle": (0, 0, 255),  # Red
                "other": (128, 128, 128)  # Gray
            }
            color = colors.get(obj_type, (255, 255, 255))
            
            # Draw bounding box
            thickness = 2 if distance < 30 else 1
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            
            # Draw label with distance
            label = f"{class_name} {conf:.2f} ({distance:.1f}m)"
            label_size, _ = cv2.getTextSize(label, font, 0.5, 2)
            
            # Background for label (beyaz background, siyah text - okunabilir)
            cv2.rectangle(frame, (x1, y1 - label_size[1] - 5),
                         (x1 + label_size[0], y1), (255, 255, 255), -1)
            cv2.putText(frame, label, (x1, y1 - 5),
                       font, 0.5, (0, 0, 0), 2)  # Siyah text, kalın
        
        return frame

