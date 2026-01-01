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
        Main decision processing function
        
        Args:
            lane_info: Information from lane detection module
            sign_info: Information from traffic sign detection module
            detection_info: Information from object detection module
            
        Returns:
            warnings: List of warning strings
            info: Dictionary with current system state information
        """
        self.frame_count += 1
        warnings = []
        
        # 1. Check lane departure
        if lane_info and lane_info.get("departure", False):
            offset = lane_info.get("offset", 0)
            if abs(offset) > DECISION_CONFIG["lane_departure_threshold"]:
                warning = "Şeride Dön" if not self._is_cooldown("lane_departure") else None
                if warning:
                    warnings.append(warning)
                    self._set_cooldown("lane_departure")
        
        # 2. Check traffic light
        if sign_info and sign_info.get("traffic_light_state"):
            light_state = sign_info["traffic_light_state"]
            if light_state == "red":
                warning = "Kırmızı Işık - Dur" if not self._is_cooldown("red_light") else None
                if warning:
                    warnings.append(warning)
                    self._set_cooldown("red_light")
            elif light_state == "yellow":
                warning = "Sarı Işık - Hazır Ol" if not self._is_cooldown("yellow_light") else None
                if warning:
                    warnings.append(warning)
                    self._set_cooldown("yellow_light")
        
        # 3. Check stop sign
        if sign_info and sign_info.get("stop_sign", False):
            warning = "Dur İşareti" if not self._is_cooldown("stop_sign") else None
            if warning:
                warnings.append(warning)
                self._set_cooldown("stop_sign")
        
        # 4. Check speed limit
        if sign_info and sign_info.get("speed_limit"):
            # In real system, compare with current speed
            speed_limit = sign_info["speed_limit"]
            # warnings.append(f"Hız Sınırı: {speed_limit} km/h")  # Info only
        
        # 5. Check close objects (vehicles, pedestrians)
        if detection_info:
            # Check closest vehicle distance
            if detection_info.get("closest_vehicle"):
                vehicle = detection_info["closest_vehicle"]
                distance = vehicle["distance"]
                
                if distance < 10:
                    warning = "Hız Düşür - Ön Araç Çok Yakın" if not self._is_cooldown("close_vehicle") else None
                    if warning:
                        warnings.append(warning)
                        self._set_cooldown("close_vehicle")
                elif distance < 20:
                    warning = "Ön Araç Yakın - Dikkatli Sür" if not self._is_cooldown("near_vehicle") else None
                    if warning:
                        warnings.append(warning)
                        self._set_cooldown("near_vehicle")
            
            # Check closest pedestrian
            if detection_info.get("closest_pedestrian"):
                pedestrian = detection_info["closest_pedestrian"]
                distance = pedestrian["distance"]
                
                if distance < 15:
                    warning = "Yaya Tespit Edildi - Yavaşla" if not self._is_cooldown("pedestrian") else None
                    if warning:
                        warnings.append(warning)
                        self._set_cooldown("pedestrian")
        
        # 6. Combined warnings (high priority)
        # Example: Red light + vehicle moving forward
        warning = None

        if (sign_info and sign_info.get("traffic_light_state") == "red" and
            detection_info and detection_info.get("vehicles")):
            warning = "RED_LIGHT_VEHICLE_AHEAD"
        info = {
            "lane_offset": lane_info.get("offset", 0) if lane_info else 0,
            "speed_limit": sign_info.get("speed_limit") if sign_info else None,
            "traffic_light": sign_info.get("traffic_light_state") if sign_info else None,
            "warning": warning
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

