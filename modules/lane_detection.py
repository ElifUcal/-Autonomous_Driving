"""
Module 1: Lane Detection and Road Analysis
Implements lane detection using OpenCV-based classical methods with Hough Transform
"""

import cv2
import numpy as np
from config import LANE_CONFIG


class LaneDetector:
    """
    Lane Detection using classical computer vision methods:
    - Perspective Transform (Bird's Eye View)
    - Canny Edge Detection
    - Hough Transform for line detection
    """
    
    def __init__(self):
        self.src_points = LANE_CONFIG["perspective_src"]
        self.dst_points = LANE_CONFIG["perspective_dst"]
        
        # Calculate perspective transform matrices
        self.M = cv2.getPerspectiveTransform(self.src_points, self.dst_points)
        self.M_inv = cv2.getPerspectiveTransform(self.dst_points, self.src_points)
        
        self.frame_width = None
        self.frame_height = None
        self.lane_center_x = None
        
    def process_frame(self, frame):
        """
        Main processing function for lane detection
        
        Args:
            frame: Input BGR frame
            
        Returns:
            result_frame: Frame with lane overlay
            lane_info: Dictionary with lane information (offset, lanes, etc.)
        """
        if self.frame_width is None:
            self.frame_height, self.frame_width = frame.shape[:2]
            self.lane_center_x = self.frame_width // 2
        
        # Step 1: Preprocess frame
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Step 2: Apply perspective transform (Bird's Eye View)
        warped = cv2.warpPerspective(gray, self.M, 
                                     (self.frame_width, self.frame_height),
                                     flags=cv2.INTER_LINEAR)
        
        # Step 3: Edge detection
        edges = self._detect_edges(warped)
        
        # Step 4: Detect lane lines
        lanes = self._detect_lanes(edges)
        
        # Step 5: Calculate lane offset
        lane_offset, lane_lines = self._calculate_lane_offset(lanes)
        
        # Step 6: Draw lanes on original frame
        result_frame = self._draw_lanes(frame, lane_lines)
        
        lane_info = {
            "offset": lane_offset,
            "lanes": lane_lines,
            "departure": abs(lane_offset) > LANE_CONFIG.get("departure_threshold", 50)
        }
        
        return result_frame, lane_info
    
    def _detect_edges(self, gray_image):
        """
        Apply Canny edge detection
        
        Args:
            gray_image: Grayscale image
            
        Returns:
            edges: Binary edge image
        """
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray_image, (5, 5), 0)
        
        # Canny edge detection
        edges = cv2.Canny(blurred, 
                         LANE_CONFIG["canny_low"],
                         LANE_CONFIG["canny_high"])
        
        return edges
    
    def _detect_lanes(self, edges):
        """
        Detect lane lines using Probabilistic Hough Transform
        
        Args:
            edges: Binary edge image
            
        Returns:
            lines: Detected lines in (rho, theta) format
        """
        # Create region of interest mask (focus on lower part of image)
        mask = np.zeros_like(edges)
        height, width = edges.shape
        polygon = np.array([
            [(width * 0.1, height), (width * 0.1, height * 0.6),
             (width * 0.9, height * 0.6), (width * 0.9, height)]
        ], dtype=np.int32)
        cv2.fillPoly(mask, polygon, 255)
        masked_edges = cv2.bitwise_and(edges, mask)
        
        # Probabilistic Hough Transform
        lines = cv2.HoughLinesP(
            masked_edges,
            rho=LANE_CONFIG["hough_rho"],
            theta=LANE_CONFIG["hough_theta"],
            threshold=LANE_CONFIG["hough_threshold"],
            minLineLength=LANE_CONFIG["min_line_length"],
            maxLineGap=LANE_CONFIG["max_line_gap"]
        )
        
        return lines
    
    def _calculate_lane_offset(self, lines):
        """
        Calculate vehicle's offset from lane center
        
        Args:
            lines: Detected lines from Hough Transform
            
        Returns:
            offset: Pixel offset from center (positive = right, negative = left)
            lane_lines: Filtered left and right lane lines
        """
        if lines is None:
            return 0, None
        
        # Separate left and right lane lines
        left_lines = []
        right_lines = []
        
        for line in lines:
            x1, y1, x2, y2 = line[0]
            
            # Calculate slope
            if x2 != x1:
                slope = (y2 - y1) / (x2 - x1)
                intercept = y1 - slope * x1
                
                # Left lane has negative slope, right lane has positive slope
                if slope < -0.3:  # Left lane
                    left_lines.append((slope, intercept))
                elif slope > 0.3:  # Right lane
                    right_lines.append((slope, intercept))
        
        # Average lines to get single left and right lane
        left_lane = self._average_lines(left_lines)
        right_lane = self._average_lines(right_lines)
        
        lane_lines = None
        offset = 0
        
        if left_lane is not None and right_lane is not None:
            # Calculate intersection at bottom of image
            bottom_y = self.frame_height
            left_x = int((bottom_y - left_lane[1]) / left_lane[0])
            right_x = int((bottom_y - right_lane[1]) / right_lane[0])
            
            # Lane center
            lane_center = (left_x + right_x) // 2
            
            # Calculate offset
            offset = lane_center - self.lane_center_x
            
            # Store lane endpoints
            top_y = int(self.frame_height * 0.6)
            left_top_x = int((top_y - left_lane[1]) / left_lane[0])
            right_top_x = int((top_y - right_lane[1]) / right_lane[0])
            
            lane_lines = {
                "left": [left_x, bottom_y, left_top_x, top_y],
                "right": [right_x, bottom_y, right_top_x, top_y],
                "center": [lane_center, bottom_y, (left_top_x + right_top_x) // 2, top_y]
            }
        
        return offset, lane_lines
    
    def _average_lines(self, lines):
        """
        Average multiple lines into a single line
        
        Args:
            lines: List of (slope, intercept) tuples
            
        Returns:
            (slope, intercept) or None
        """
        if not lines:
            return None
        
        avg_slope = np.mean([line[0] for line in lines])
        avg_intercept = np.mean([line[1] for line in lines])
        
        return (avg_slope, avg_intercept)
    
    def _draw_lanes(self, frame, lane_lines):
        """
        Draw detected lanes on the frame
        
        Args:
            frame: Input frame
            lane_lines: Dictionary with left, right, and center lane coordinates
            
        Returns:
            result: Frame with lanes drawn
        """
        result = frame.copy()
        
        if lane_lines is None:
            return result
        
        # Draw left lane
        if "left" in lane_lines:
            left = lane_lines["left"]
            cv2.line(result, (left[0], left[1]), (left[2], left[3]), 
                    (255, 0, 0), 5)  # Blue
        
        # Draw right lane
        if "right" in lane_lines:
            right = lane_lines["right"]
            cv2.line(result, (right[0], right[1]), (right[2], right[3]), 
                    (0, 0, 255), 5)  # Red
        
        # Draw center line (vehicle path)
        if "center" in lane_lines:
            center = lane_lines["center"]
            cv2.line(result, (center[0], center[1]), (center[2], center[3]), 
                    (0, 255, 0), 3)  # Green
        
        # Draw lane fill (polygon)
        if "left" in lane_lines and "right" in lane_lines:
            left = lane_lines["left"]
            right = lane_lines["right"]
            lane_poly = np.array([
                [left[0], left[1]], [left[2], left[3]],
                [right[2], right[3]], [right[0], right[1]]
            ], dtype=np.int32)
            overlay = result.copy()
            cv2.fillPoly(overlay, [lane_poly], (0, 255, 0))
            cv2.addWeighted(overlay, 0.3, result, 0.7, 0, result)
        
        return result

