import os
import cv2
import numpy as np
from ultralytics import YOLO
"""
Module 2: Traffic Sign and Traffic Light Recognition
Uses YOLOv8 for real-time traffic sign and traffic light detection
"""

import cv2
import numpy as np
from ultralytics import YOLO
from config import TRAFFIC_SIGN_CONFIG, OBJECT_DETECTION_CONFIG

try:
    import torch
except Exception:
    torch = None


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
        # Önce özel model var mı kontrol et
        custom_model = TRAFFIC_SIGN_CONFIG.get("custom_model_path")
        if custom_model and os.path.exists(custom_model):
            print(f"✓ Loading custom traffic sign model: {custom_model}")
            try:
                self.model = YOLO(custom_model)
                self.is_custom_model = True
                print("✓ Custom model loaded successfully (supports 100+ traffic sign classes)")
            except Exception as e:
                print(f"Warning: Could not load custom model ({e}), falling back to default")
                self.is_custom_model = False
                model_path = TRAFFIC_SIGN_CONFIG.get("model_name") or OBJECT_DETECTION_CONFIG["model_name"]
        else:
            self.is_custom_model = False
            if model_path is None:
                model_path = TRAFFIC_SIGN_CONFIG.get("model_name") or OBJECT_DETECTION_CONFIG["model_name"]
        
        # Özel model yoksa, normal model yükle
        if not self.is_custom_model:
            # Daha iyi tabela tespiti için model boyutunu artır (opsiyonel)
            # YOLOv8n (nano) -> YOLOv8m (medium) daha iyi accuracy verir
            self.use_larger_model = TRAFFIC_SIGN_CONFIG.get("use_larger_model", True)  # Default True
            if self.use_larger_model and "yolov8n" in model_path.lower():
                # Otomatik olarak medium model'e geç (daha iyi tabela tespiti)
                try:
                    medium_model = model_path.replace("yolov8n", "yolov8m")
                    print(f"✓ Attempting to use larger model for better sign detection: {medium_model}")
                    self.model = YOLO(medium_model)
                    print("✓ Loaded YOLOv8m for better sign detection")
                except Exception as e:
                    print(f"Warning: Could not load larger model ({e}), trying default {model_path}")
                    try:
                        self.model = YOLO(model_path)
                        print(f"✓ Using default model: {model_path}")
                    except Exception:
                        print("Warning: Could not load model. Using default YOLOv8n.")
                        self.model = YOLO("yolov8n.pt")
            else:
                try:
                    self.model = YOLO(model_path)
                    print(f"✓ Loaded model: {model_path}")
                except Exception as e:
                    print(f"Warning: Could not load model {model_path}. Using default YOLOv8n.")
                    self.model = YOLO("yolov8n.pt")
        
        # COCO class IDs that matter for this baseline:
        # 9: traffic light, 11: stop sign
        # ÖZEL MODEL'de 100+ trafik işareti class'ı olabilir (yaya geçidi, sağa dönüş yok, vb.)
        self.coco_relevant = set(TRAFFIC_SIGN_CONFIG.get("classes", [9, 11]))
        
        # Özel model kullanıyorsak, tüm class'ları kabul et
        if self.is_custom_model:
            self.coco_relevant = None  # Tüm class'lar
            print("✓ Custom model: Will detect all traffic sign classes")
        
        # Traffic light states (will be inferred from bounding box position/color)
        self.traffic_light_states = ["red", "yellow", "green", "unknown"]
        
        # Tabela tespiti için balanced ayarlar (FPS + accuracy)
        self.confidence_threshold = float(TRAFFIC_SIGN_CONFIG.get("confidence_threshold", 0.25))  # Düşük (maksimum tespit)
        self.iou_threshold = float(TRAFFIC_SIGN_CONFIG.get("iou_threshold", 0.40))  # Düşük (yakın tabelalar)
        # Balanced input size (1280 çok yavaş, 640 çok düşük accuracy)
        self.imgsz = int(TRAFFIC_SIGN_CONFIG.get("imgsz", 960))  # 960px - balanced
        self.infer_every = int(TRAFFIC_SIGN_CONFIG.get("infer_every", 1))  # Her frame

        # ROI settings (artık kullanılmıyor - tek inference)
        self.roi_y_end = float(TRAFFIC_SIGN_CONFIG.get("roi_y_end", 1.0))  # Tüm frame
        self.light_roi_y_end = float(TRAFFIC_SIGN_CONFIG.get("light_roi_y_end", 0.45))  # Not used anymore

        # Runtime / cache
        self.frame_idx = 0
        self.last_detections = []
        self.last_sign_info = None

        # Device / half precision
        self.device = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"
        self.use_half = bool(self.device == "cuda")
        
        # Temporal voting for traffic light states (majority vote over last N frames)
        self.temporal_state_history = []  # List of state strings
        self.temporal_window_size = 7  # Vote over last 7 frames
    
    def process_frame(self, frame):
        """
        Detect traffic signs and traffic lights in the frame
        
        Args:
            frame: Input BGR frame
            
        Returns:
            result_frame: Frame with detected signs/lights annotated
            sign_info: Dictionary with detected signs information
        """
        self.frame_idx += 1

        # Speed mode: skip inference on some frames, reuse last detections
        if self.infer_every > 1 and (self.frame_idx % self.infer_every != 0) and self.last_sign_info is not None:
            self._draw_detections_inplace(frame, self.last_detections)
            return frame, self.last_sign_info

        h, w = frame.shape[:2]

        # PERFORMANS OPTİMİZASYONU: TEK INFERENCE (2x inference yerine)
        # Tüm frame'de hem tabelalar hem trafik ışıkları için tek seferde tespit
        
        results = self.model.predict(
            source=frame,  # TÜM FRAME - tek inference
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            imgsz=self.imgsz,
            device=self.device,
            half=self.use_half,
            verbose=False,
        )
        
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
                x1, y1, x2, y2 = boxes.xyxy[i].cpu().numpy()
                confidence = float(boxes.conf[i].cpu().numpy())
                cls = int(boxes.cls[i].cpu().numpy())
                class_name = self.model.names[cls]

                # Özel model: Tüm class'ları kabul et (100+ trafik işareti)
                # COCO model: Sadece relevant class'lar (9: traffic light, 11: stop sign)
                if self.coco_relevant is not None and cls not in self.coco_relevant:
                    continue

                # Full frame coords
                x1f, y1f, x2f, y2f = float(x1), float(y1), float(x2), float(y2)
                
                # Detection type belirleme
                detection_type = None
                if cls == 9:
                    detection_type = "traffic_light"
                elif cls == 11:
                    detection_type = "stop_sign"
                elif self.is_custom_model:
                    # Özel model: Tüm trafik işaretleri için genel "sign" type
                    # Class name'e göre filtrele (traffic sign, pedestrian crossing, vb.)
                    class_lower = class_name.lower()
                    if any(keyword in class_lower for keyword in 
                           ["sign", "crossing", "pedestrian", "entry", "yield", "limit", "speed"]):
                        detection_type = "traffic_sign"
                    else:
                        continue  # Trafik işareti değilse atla
                
                if detection_type is None:
                    continue
                
                detections.append({
                    "bbox": [x1f, y1f, x2f, y2f],
                    "class": class_name,
                    "class_id": cls,
                    "confidence": confidence,
                    "type": detection_type,
                })
        
        # Detections'ı parse et ve sign_info'ya ekle
        for det in detections:
            detection_type = det["type"]
            x1f, y1f, x2f, y2f = det["bbox"]
            confidence = det["confidence"]
            
            # Update sign_info
            if detection_type == "traffic_light":
                # Trafik ışığı state tespiti (full frame'den)
                light_state = self._detect_traffic_light_state(frame, x1f, y1f, x2f, y2f)
                det["traffic_light_state"] = light_state
                
                # Temporal voting: add to history and get majority vote
                self.temporal_state_history.append(light_state)
                if len(self.temporal_state_history) > self.temporal_window_size:
                    self.temporal_state_history.pop(0)
                
                # Majority vote
                if len(self.temporal_state_history) > 0:
                    state_counts = {}
                    for s in self.temporal_state_history:
                        state_counts[s] = state_counts.get(s, 0) + 1
                    final_state = max(state_counts, key=state_counts.get)
                else:
                    final_state = light_state
                
                sign_info["traffic_lights"].append(
                    {
                        "state": final_state.upper(),  # RED/YELLOW/GREEN/UNKNOWN
                        "confidence": confidence,
                        "bbox": [x1f, y1f, x2f, y2f],
                    }
                )
                sign_info["traffic_light_state"] = final_state.upper()
                det["traffic_light_state"] = final_state.upper()
                
            elif detection_type == "stop_sign":
                sign_info["stop_sign"] = True
                sign_info["signs"].append("Stop")
            elif detection_type == "traffic_sign":
                # Özel model: Genel trafik işareti (yaya geçidi, sağa dönüş yok, vb.)
                sign_name = det["class"]
                if sign_name not in sign_info["signs"]:
                    sign_info["signs"].append(sign_name)
        
        # Draw detections on frame (in-place for speed)
        self._draw_detections_inplace(frame, detections)

        # Cache for skipped frames
        self.last_detections = detections
        self.last_sign_info = sign_info

        return frame, sign_info
    
    # NOTE: _classify_detection removed for speed/stability; we now rely on explicit class IDs.
    
    def _detect_traffic_light_state(self, frame, x1, y1, x2, y2):
        """
        Detect traffic light state (RED/YELLOW/GREEN) from bounding box using HSV color analysis.
        
        Args:
            frame: Input frame (ROI region)
            x1, y1, x2, y2: Bounding box coordinates (in ROI frame)
            
        Returns:
            State string: "red", "yellow", "green", or "unknown"
        """
        # Extract ROI from bounding box
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        roi = frame[max(0, y1):min(frame.shape[0], y2), 
                   max(0, x1):min(frame.shape[1], x2)]
        
        if roi.size == 0 or roi.shape[0] < 5 or roi.shape[1] < 5:
            return "unknown"
        
        # Convert to HSV for color detection
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        
        # Crop center region (25% from edges) to avoid bbox edges
        h_roi, w_roi = roi.shape[:2]
        crop_margin = 0.25
        y_start = int(h_roi * crop_margin)
        y_end = int(h_roi * (1 - crop_margin))
        x_start = int(w_roi * crop_margin)
        x_end = int(w_roi * (1 - crop_margin))
        hsv_cropped = hsv[y_start:y_end, x_start:x_end]
        
        if hsv_cropped.size == 0:
            hsv_cropped = hsv
        
        # Define HSV color ranges with stricter thresholds
        # RED (wraps around in HSV, need two ranges)
        red_lower1 = np.array([0, 90, 90])    # Lower threshold
        red_upper1 = np.array([10, 255, 255])
        red_lower2 = np.array([170, 90, 90])
        red_upper2 = np.array([180, 255, 255])
        
        red_mask1 = cv2.inRange(hsv_cropped, red_lower1, red_upper1)
        red_mask2 = cv2.inRange(hsv_cropped, red_lower2, red_upper2)
        red_mask = cv2.bitwise_or(red_mask1, red_mask2)
        red_pixels = np.sum(red_mask > 0)
        
        # YELLOW
        yellow_lower = np.array([20, 90, 90])
        yellow_upper = np.array([30, 255, 255])
        yellow_mask = cv2.inRange(hsv_cropped, yellow_lower, yellow_upper)
        yellow_pixels = np.sum(yellow_mask > 0)
        
        # GREEN - Genişletilmiş range (yeşil ışıklar genelde 50-80 arası ama bazen 35-90 arası olabilir)
        green_lower = np.array([35, 50, 50])   # Daha düşük threshold (karanlıkta da çalışsın)
        green_upper = np.array([90, 255, 255])  # Daha geniş range
        green_mask = cv2.inRange(hsv_cropped, green_lower, green_upper)
        green_pixels = np.sum(green_mask > 0)
        
        # Calculate normalized coverage ratios
        total_pixels = hsv_cropped.shape[0] * hsv_cropped.shape[1]
        if total_pixels == 0:
            return "unknown"
        
        red_ratio = red_pixels / total_pixels
        yellow_ratio = yellow_pixels / total_pixels
        green_ratio = green_pixels / total_pixels
        
        # Adaptive threshold: RED için daha yüksek, GREEN için daha düşük (yeşil daha zor tespit ediliyor)
        red_threshold = 0.035
        yellow_threshold = 0.030
        green_threshold = 0.020  # Yeşil için daha düşük threshold
        
        # Determine state: require both threshold AND dominance
        # Priority: RED > YELLOW > GREEN (çünkü kırmızı en kritik)
        if red_ratio > red_threshold and red_ratio > yellow_ratio and red_ratio > green_ratio:
            return "red"
        elif yellow_ratio > yellow_threshold and yellow_ratio > green_ratio and yellow_ratio > red_ratio:
            return "yellow"
        elif green_ratio > green_threshold and green_ratio > red_ratio * 0.5:  # Yeşil için daha esnek
            # Yeşil tespiti: threshold'u geçtiyse ve kırmızıdan çok daha fazlaysa
            return "green"
        else:
            return "unknown"
    
    def _calculate_iou(self, bbox1, bbox2):
        """
        Calculate Intersection over Union (IOU) for two bounding boxes
        
        Args:
            bbox1, bbox2: [x1, y1, x2, y2]
            
        Returns:
            IOU value (0.0 - 1.0)
        """
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2
        
        # Intersection
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)
        
        if x2_i < x1_i or y2_i < y1_i:
            return 0.0
        
        intersection = (x2_i - x1_i) * (y2_i - y1_i)
        
        # Union
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection
        
        if union == 0:
            return 0.0
        
        return intersection / union
    
    def _draw_detections_inplace(self, frame, detections):
        """
        Draw detected traffic signs and lights on frame
        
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
            det_type = det["type"]
            
            # Choose color based on detection type (sarı kullanma - okunmuyor)
            if det_type == "traffic_light":
                # Choose color by estimated state for immediate readability
                state = None
                if "traffic_light_state" in det:
                    state = det["traffic_light_state"]
                # State'e göre renk
                if state and state.upper() == "RED":
                    color = (0, 0, 255)  # Red
                elif state and state.upper() == "GREEN":
                    color = (0, 255, 0)  # Green
                elif state and state.upper() == "YELLOW":
                    color = (0, 165, 255)  # Orange (sarı yerine)
                else:
                    color = (255, 255, 255)  # White (unknown)
            elif det_type == "stop_sign":
                color = (0, 0, 255)  # Red
            else:
                color = (255, 255, 255)  # White (sarı yerine)
            
            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # Draw label (siyah text, beyaz background - okunabilir)
            state_text = ""
            if det_type == "traffic_light" and "traffic_light_state" in det:
                state_text = f" [{det['traffic_light_state'].upper()}]"
            label = f"{det_type}{state_text}: {conf:.2f}"
            label_size, _ = cv2.getTextSize(label, font, 0.6, 2)
            # Beyaz background
            cv2.rectangle(frame, (x1, y1 - label_size[1] - 10),
                         (x1 + label_size[0], y1), (255, 255, 255), -1)
            # Siyah text (okunabilir)
            cv2.putText(frame, label, (x1, y1 - 5),
                       font, 0.6, (0, 0, 0), 2)
        
        return frame

