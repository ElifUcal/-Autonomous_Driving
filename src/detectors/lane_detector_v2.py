"""
Professional Lane Detection with Sliding Window + Polynomial Fit + Temporal Smoothing
Fixes: unstable lanes, wild curves, off-road lines
"""
import cv2
import numpy as np
from collections import deque


class LaneDetectorV2:
    """
    Robust lane detection:
    - CLAHE + adaptive threshold
    - Bird's-eye perspective
    - Sliding window histogram
    - 2nd order polynomial fit
    - Search around poly (recovery)
    - EMA temporal smoothing
    - Outlier rejection
    """
    
    def __init__(self, cfg):
        self.cfg = cfg
        lane_cfg = cfg.get('lane', {})
        
        # Smoothing history
        self.left_fit_history = deque(maxlen=lane_cfg.get('smooth_frames', 5))
        self.right_fit_history = deque(maxlen=lane_cfg.get('smooth_frames', 5))
        self.last_good_left = None
        self.last_good_right = None
        self.confidence = 0.0
        
        # Perspective points (will be computed dynamically or from config)
        self.M = None
        self.Minv = None
        
    def process(self, frame):
        """Main entry: returns overlay frame + lane_info dict"""
        h, w = frame.shape[:2]
        
        # 1) Preprocess
        warped, self.M, self.Minv = self._preprocess_and_warp(frame)
        
        # 2) Binary threshold
        binary = self._binary_threshold(warped)
        
        # 3) Find lane pixels
        left_fit, right_fit, confidence = self._find_lane_pixels(binary)
        
        # 4) Smooth
        left_fit = self._smooth_fit(left_fit, self.left_fit_history, self.last_good_left)
        right_fit = self._smooth_fit(right_fit, self.right_fit_history, self.last_good_right)
        
        if left_fit is not None:
            self.last_good_left = left_fit
        if right_fit is not None:
            self.last_good_right = right_fit
        self.confidence = confidence
        
        # 5) Compute metrics
        lane_info = self._compute_metrics(left_fit, right_fit, h, w)
        lane_info['confidence'] = confidence
        
        # 6) Draw overlay
        result = self._draw_overlay(frame, left_fit, right_fit, lane_info)
        
        return result, lane_info
    
    def _preprocess_and_warp(self, frame):
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # CLAHE for shadow/night
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        enhanced = clahe.apply(gray)
        
        # Perspective transform
        src = np.float32([
            [w*0.45, h*0.65],
            [w*0.55, h*0.65],
            [w*0.1, h],
            [w*0.9, h]
        ])
        dst = np.float32([
            [w*0.25, 0],
            [w*0.75, 0],
            [w*0.25, h],
            [w*0.75, h]
        ])
        M = cv2.getPerspectiveTransform(src, dst)
        Minv = cv2.getPerspectiveTransform(dst, src)
        warped = cv2.warpPerspective(enhanced, M, (w, h), flags=cv2.INTER_LINEAR)
        
        return warped, M, Minv
    
    def _binary_threshold(self, warped):
        # Adaptive + morphology
        binary = cv2.adaptiveThreshold(warped, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY, 15, -2)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3,3))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        return binary
    
    def _find_lane_pixels(self, binary):
        h, w = binary.shape
        # Histogram on lower half
        histogram = np.sum(binary[h//2:, :], axis=0)
        midpoint = w // 2
        left_base = np.argmax(histogram[:midpoint]) if np.max(histogram[:midpoint]) > 50 else midpoint//2
        right_base = np.argmax(histogram[midpoint:]) + midpoint if np.max(histogram[midpoint:]) > 50 else midpoint + midpoint//2
        
        # Sliding window
        nwindows = 9
        window_height = h // nwindows
        margin = 80
        minpix = 50
        
        left_lane_inds = []
        right_lane_inds = []
        
        nonzero = binary.nonzero()
        nonzeroy = np.array(nonzero[0])
        nonzerox = np.array(nonzero[1])
        
        left_current = left_base
        right_current = right_base
        
        for window in range(nwindows):
            win_y_low = h - (window + 1) * window_height
            win_y_high = h - window * window_height
            
            win_xleft_low = left_current - margin
            win_xleft_high = left_current + margin
            win_xright_low = right_current - margin
            win_xright_high = right_current + margin
            
            good_left_inds = ((nonzeroy >= win_y_low) & (nonzeroy < win_y_high) &
                             (nonzerox >= win_xleft_low) & (nonzerox < win_xleft_high)).nonzero()[0]
            good_right_inds = ((nonzeroy >= win_y_low) & (nonzeroy < win_y_high) &
                              (nonzerox >= win_xright_low) & (nonzerox < win_xright_high)).nonzero()[0]
            
            left_lane_inds.append(good_left_inds)
            right_lane_inds.append(good_right_inds)
            
            if len(good_left_inds) > minpix:
                left_current = int(np.mean(nonzerox[good_left_inds]))
            if len(good_right_inds) > minpix:
                right_current = int(np.mean(nonzerox[good_right_inds]))
        
        left_lane_inds = np.concatenate(left_lane_inds)
        right_lane_inds = np.concatenate(right_lane_inds)
        
        leftx = nonzerox[left_lane_inds]
        lefty = nonzeroy[left_lane_inds]
        rightx = nonzerox[right_lane_inds]
        righty = nonzeroy[right_lane_inds]
        
        left_fit = None
        right_fit = None
        confidence = 0.0
        
        if len(leftx) > 100:
            left_fit = np.polyfit(lefty, leftx, 2)
            confidence += 0.5
        if len(rightx) > 100:
            right_fit = np.polyfit(righty, rightx, 2)
            confidence += 0.5
        
        return left_fit, right_fit, confidence
    
    def _smooth_fit(self, new_fit, history, last_good):
        if new_fit is None:
            return last_good
        
        # Outlier check
        if last_good is not None:
            diff = np.abs(new_fit - last_good)
            if np.any(diff > np.array([0.001, 1.0, 100.0])):  # Too different
                return last_good
        
        history.append(new_fit)
        if len(history) > 0:
            return np.mean(history, axis=0)
        return new_fit
    
    def _compute_metrics(self, left_fit, right_fit, h, w):
        info = {
            'offset_px': 0,
            'offset_m': 0.0,
            'curvature_m': 0.0,
            'heading_deg': 0.0
        }
        
        if left_fit is None or right_fit is None:
            return info
        
        y_eval = h - 1
        left_x = left_fit[0]*y_eval**2 + left_fit[1]*y_eval + left_fit[2]
        right_x = right_fit[0]*y_eval**2 + right_fit[1]*y_eval + right_fit[2]
        
        lane_center = (left_x + right_x) / 2
        car_center = w / 2
        offset_px = lane_center - car_center
        
        # Approx scale: 3.7m lane width
        lane_width_px = abs(right_x - left_x)
        if lane_width_px > 0:
            m_per_px = 3.7 / lane_width_px
            offset_m = offset_px * m_per_px
        else:
            offset_m = 0.0
        
        # Curvature
        y_m_per_px = 30 / h  # 30m view distance
        left_fit_m = np.polyfit(np.linspace(0, h-1, h)*y_m_per_px,
                                left_fit[0]*np.linspace(0, h-1, h)**2 + left_fit[1]*np.linspace(0, h-1, h) + left_fit[2]*m_per_px,
                                2)
        curvature = ((1 + (2*left_fit_m[0]*h*y_m_per_px + left_fit_m[1])**2)**1.5) / abs(2*left_fit_m[0])
        
        # Heading (simplistic)
        heading = np.arctan2(right_x - left_x, h) * 180 / np.pi - 90
        
        info['offset_px'] = int(offset_px)
        info['offset_m'] = round(offset_m, 2)
        info['curvature_m'] = round(curvature, 1)
        info['heading_deg'] = round(heading, 1)
        
        return info
    
    def _draw_overlay(self, frame, left_fit, right_fit, lane_info):
        if left_fit is None or right_fit is None or self.Minv is None:
            return frame
        
        h, w = frame.shape[:2]
        ploty = np.linspace(0, h-1, h)
        
        left_fitx = left_fit[0]*ploty**2 + left_fit[1]*ploty + left_fit[2]
        right_fitx = right_fit[0]*ploty**2 + right_fit[1]*ploty + right_fit[2]
        
        # Clamp to frame bounds
        left_fitx = np.clip(left_fitx, 0, w-1)
        right_fitx = np.clip(right_fitx, 0, w-1)
        
        # Create lane area overlay
        warp_zero = np.zeros((h, w), dtype=np.uint8)
        color_warp = np.dstack((warp_zero, warp_zero, warp_zero))
        
        pts_left = np.array([np.transpose(np.vstack([left_fitx, ploty]))])
        pts_right = np.array([np.flipud(np.transpose(np.vstack([right_fitx, ploty])))])
        pts = np.hstack((pts_left, pts_right))
        
        cv2.fillPoly(color_warp, np.int_([pts]), (0, 255, 0))
        newwarp = cv2.warpPerspective(color_warp, self.Minv, (w, h))
        
        result = cv2.addWeighted(frame, 1, newwarp, 0.3, 0)
        
        # Draw lane lines
        cv2.polylines(result, np.int_([pts_left]), False, (255, 255, 255), 10)
        cv2.polylines(result, np.int_([pts_right]), False, (255, 255, 255), 10)
        
        return result

