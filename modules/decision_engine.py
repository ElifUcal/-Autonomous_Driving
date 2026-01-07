"""
Decision Engine Module
Integrates information from all modules and generates driver warnings
"""

from config import DECISION_CONFIG


class DecisionEngine:
    """
    Rule-based decision engine that combines information from:
    - Lane Detection Module
    - Traffic Sign Detection Module
    - Object Detection Module
    
    Generates appropriate warnings for the driver
    """
    
    def __init__(self):
        self.warning_cooldown = {}
        self.frame_count = 0
    
    def process(self, lane_info, sign_info, detection_info):
        """
        Main decision processing function (NO LANE DETECTION - simplified)
        
        Args:
            lane_info: None (lane detection removed)
            sign_info: Information from traffic sign detection module
            detection_info: Information from object detection module
            
        Returns:
            warnings: List of warning strings
            info: Dictionary with current system state information
        """
        self.frame_count += 1
        warnings = []
        
        # 1. Check traffic light (RED/YELLOW/GREEN/UNKNOWN)
        if sign_info and sign_info.get("traffic_light_state"):
            light_state = sign_info["traffic_light_state"].upper()
            
            if light_state == "RED":
                warning = "KIRMIZI IŞIK – DUR" if not self._is_cooldown("red_light") else None
                if warning:
                    warnings.append(warning)
                    self._set_cooldown("red_light")
            elif light_state == "YELLOW":
                warning = "SARI – HAZIR OL" if not self._is_cooldown("yellow_light") else None
                if warning:
                    warnings.append(warning)
                    self._set_cooldown("yellow_light")
            elif light_state == "GREEN":
                warning = "YEŞİL – DEVAM" if not self._is_cooldown("green_light") else None
                # Green is informational, not urgent - don't spam
                # if warning:
                #     warnings.append(warning)
            elif light_state == "UNKNOWN":
                if len(sign_info.get("traffic_lights", [])) > 0:
                    warning = "IŞIK VAR – DİKKAT" if not self._is_cooldown("unknown_light") else None
                    if warning:
                        warnings.append(warning)
                        self._set_cooldown("unknown_light")
        
        # 2. Check stop sign
        if sign_info and sign_info.get("stop_sign", False):
            warning = "DUR İŞARETİ – DUR" if not self._is_cooldown("stop_sign") else None
            if warning:
                warnings.append(warning)
                self._set_cooldown("stop_sign")
        
        # 3. Check speed limit (informational only, no warning)
        speed_limit = None
        if sign_info:
            speed_limit = sign_info.get("speed_limit")
            if speed_limit is None:
                speed_limit = "Unsupported"  # COCO doesn't support speed limit signs
        
        # 4. Check close objects (vehicles, pedestrians, bicycles)
        nearest_objects = {
            "cars": 0,
            "pedestrians": 0,
            "bicycles": 0
        }
        
        if detection_info:
            # Count nearest objects
            vehicles = detection_info.get("vehicles", [])
            pedestrians = detection_info.get("pedestrians", [])
            bicycles = detection_info.get("bicycles", [])
            
            nearest_objects["cars"] = len(vehicles)
            nearest_objects["pedestrians"] = len(pedestrians)
            nearest_objects["bicycles"] = len(bicycles)
            
            # Check closest vehicle distance
            if detection_info.get("closest_vehicle"):
                vehicle = detection_info["closest_vehicle"]
                distance = vehicle.get("distance", 999)
                
                if distance < 10:
                    warning = "ÖN ARAÇ ÇOK YAKIN – HIZ DÜŞÜR" if not self._is_cooldown("close_vehicle") else None
                    if warning:
                        warnings.append(warning)
                        self._set_cooldown("close_vehicle")
                elif distance < 20:
                    warning = "ÖN ARAÇ YAKIN – DİKKATLİ SÜR" if not self._is_cooldown("near_vehicle") else None
                    if warning:
                        warnings.append(warning)
                        self._set_cooldown("near_vehicle")
            
            # Check closest pedestrian
            if detection_info.get("closest_pedestrian"):
                pedestrian = detection_info["closest_pedestrian"]
                distance = pedestrian.get("distance", 999)
                
                if distance < 15:
                    warning = "YAYA TESPİT EDİLDİ – YAVAŞLA" if not self._is_cooldown("pedestrian") else None
                    if warning:
                        warnings.append(warning)
                        self._set_cooldown("pedestrian")
            
            # Check closest bicycle
            if detection_info.get("closest_bicycle"):
                bicycle = detection_info["closest_bicycle"]
                distance = bicycle.get("distance", 999)
                
                if distance < 10:
                    warning = "BİSİKLET YAKIN – DİKKAT" if not self._is_cooldown("bicycle") else None
                    if warning:
                        warnings.append(warning)
                        self._set_cooldown("bicycle")
        
        # Build info dictionary
        info = {
            "speed_limit": speed_limit,
            "traffic_light": sign_info.get("traffic_light_state") if sign_info else None,
            "nearest_objects": nearest_objects,
            "vehicles_count": nearest_objects["cars"],
            "pedestrians_count": nearest_objects["pedestrians"],
            "bicycles_count": nearest_objects["bicycles"]
        }
        
        return warnings, info
    
    def _is_cooldown(self, warning_type):
        """
        Check if warning type is in cooldown period
        
        Args:
            warning_type: Type of warning
            
        Returns:
            True if in cooldown, False otherwise
        """
        if warning_type not in self.warning_cooldown:
            return False
        
        cooldown_frames = DECISION_CONFIG["warning_cooldown"]
        return (self.frame_count - self.warning_cooldown[warning_type]) < cooldown_frames
    
    def _set_cooldown(self, warning_type):
        """
        Set cooldown for warning type
        
        Args:
            warning_type: Type of warning
        """
        self.warning_cooldown[warning_type] = self.frame_count

