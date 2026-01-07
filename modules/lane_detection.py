"""
Module 1: Lane Detection and Road Analysis

PROFESYONEL ŞERİT TAKİP PİPELİNE:
1. ROI + Perspektif (bird's-eye) ile yolu düzleştir
2. Renk + Gradient ile şeritleri çıkar
3. Sliding Window + Polynomial Fit ile şerit eğrilerini takip et
4. Zamansal Filtre (EMA/Kalman) ile titremeyi kes
5. Sonuçları videoya geri çiz

Upgrade:
- Sliding window + polynomial fit in bird's-eye view (more robust than Hough)
- Temporal smoothing via EMA + Kalman filter for ultra-stable lanes
- Provides offset + heading estimate

Overlay removal requirement:
- The previous version drew a GREEN center-line and GREEN lane fill plus a RED right lane.
- Those were primarily for visualizing the \"drivable corridor\" and vehicle path guidance.
- Now we draw only lane boundaries (config-controlled) with neutral color.
"""

import cv2
import numpy as np
from config import LANE_CONFIG


class LaneDetector:
    def __init__(self):
        # Perspective points are authored for a base resolution (typically 1280x720).
        # If we use them as-is on other resolutions, bird-eye will be wrong -> lanes float/curve badly.
        self.src_points_base = np.array(LANE_CONFIG["perspective_src"], dtype=np.float32)
        self.dst_points_base = np.array(LANE_CONFIG["perspective_dst"], dtype=np.float32)
        self.base_w, self.base_h = LANE_CONFIG.get("perspective_base_size", (1280, 720))

        self.M = None
        self.M_inv = None

        self.frame_width = None
        self.frame_height = None

        # Smoothed polynomial coefficients (left/right): ax^2 + bx + c
        # EMA: Exponential Moving Average (hızlı, basit)
        self.left_fit_ema = None
        self.right_fit_ema = None
        
        # Kalman Filter state (daha güçlü, daha stabil)
        self.use_kalman = LANE_CONFIG.get("use_kalman", False)
        if self.use_kalman:
            self.left_kalman = self._init_kalman()
            self.right_kalman = self._init_kalman()

    def process_frame(self, frame):
        """
        PROFESYONEL ŞERİT TAKİP PİPELİNE:
        1. ROI + Perspektif (bird's-eye) ile yolu düzleştir
        2. Renk + Gradient ile şeritleri çıkar
        3. Sliding Window + Polynomial Fit ile şerit eğrilerini takip et
        4. Zamansal Filtre (EMA/Kalman) ile titremeyi kes
        5. Sonuçları videoya geri çiz
        
        In-place annotation: this function draws on the provided frame to reduce copies.
        Returns (frame, lane_info).
        """
        if self.frame_width is None:
            self.frame_height, self.frame_width = frame.shape[:2]

        lane_info = {
            "detected": False,
            "offset_px": 0.0,
            "offset_m": 0.0,
            "heading_deg": 0.0,
            "departure": False,
        }

        # ===== ADIM 1: ROI + PERSPEKTİF (BIRD'S-EYE) İLE YOLU DÜZLEŞTİR =====
        # ROI: Sadece yolun olduğu alt bölgeyi al (gökyüzü ve gereksiz bölgeleri atla)
        roi_y_start = float(LANE_CONFIG.get("roi_y_start", 0.55))
        y0 = int(self.frame_height * roi_y_start)
        roi_frame = frame[y0:, :].copy()
        
        # Update perspective matrices for this resolution
        self._ensure_perspective(self.frame_width, self.frame_height)
        
        # Bird's-eye transform: Yolu düzleştir (perspektif dönüşümü)
        # ROI frame'in boyutuna göre perspektif noktalarını ayarla
        roi_h, roi_w = roi_frame.shape[:2]
        roi_src = self.src_points_base.copy()
        roi_src[:, 1] -= y0  # ROI'ye göre y koordinatlarını ayarla
        sx = float(roi_w) / float(self.base_w)
        sy = float(roi_h) / float(self.base_h)
        roi_src[:, 0] *= sx
        roi_src[:, 1] *= sy
        roi_dst = self.dst_points_base.copy()
        roi_dst[:, 0] *= sx
        roi_dst[:, 1] *= sy
        
        M_roi = cv2.getPerspectiveTransform(roi_src, roi_dst)
        M_roi_inv = cv2.getPerspectiveTransform(roi_dst, roi_src)
        warped = cv2.warpPerspective(roi_frame, M_roi, (roi_w, roi_h))

        # ===== ADIM 2: RENK + GRADIENT İLE ŞERİTLERİ ÇIKAR =====
        binary = self._binary_lane_mask(warped)

        # ===== ADIM 3: SLIDING WINDOW + POLYNOMIAL FIT İLE ŞERİT EĞRİLERİNİ TAKİP ET =====
        fits = self._fit_lanes(binary)
        if fits is None:
            return frame, lane_info

        left_fit, right_fit = fits

        # ===== ADIM 4: ZAMANSAL FİLTRE (EMA/KALMAN) İLE TİTREMEYİ KES =====
        if self.use_kalman:
            left_fit = self._kalman_update(self.left_kalman, left_fit)
            right_fit = self._kalman_update(self.right_kalman, right_fit)
        else:
            # EMA: Exponential Moving Average (daha hızlı, daha basit)
            alpha = float(LANE_CONFIG.get("ema_alpha", 0.2))
            self.left_fit_ema = self._ema(self.left_fit_ema, left_fit, alpha)
            self.right_fit_ema = self._ema(self.right_fit_ema, right_fit, alpha)
            left_fit = self.left_fit_ema
            right_fit = self.right_fit_ema

        # ===== METRİKLER: Offset + Heading Hesapla =====
        y_eval = roi_h - 1
        left_x = left_fit[0] * y_eval**2 + left_fit[1] * y_eval + left_fit[2]
        right_x = right_fit[0] * y_eval**2 + right_fit[1] * y_eval + right_fit[2]
        lane_center_x = (left_x + right_x) / 2.0
        vehicle_center_x = roi_w / 2.0
        offset_px = lane_center_x - vehicle_center_x

        xm_per_pix = float(LANE_CONFIG.get("xm_per_pix", 3.7 / 700))
        offset_m = offset_px * xm_per_pix

        # Heading estimate: use centerline slope at bottom
        center_fit = (left_fit + right_fit) / 2.0
        y2 = y_eval - 50
        x1 = center_fit[0] * y_eval**2 + center_fit[1] * y_eval + center_fit[2]
        x2 = center_fit[0] * y2**2 + center_fit[1] * y2 + center_fit[2]
        dx = x1 - x2
        heading_rad = np.arctan2(dx, 50.0)
        heading_deg = float(np.degrees(heading_rad))

        lane_info.update(
            {
                "detected": True,
                "offset_px": float(offset_px),
                "offset_m": float(offset_m),
                "heading_deg": heading_deg,
                "departure": abs(offset_px) > float(LANE_CONFIG.get("departure_threshold", 50)),
            }
        )

        # ===== ADIM 5: SONUÇLARI VİDEYA GERİ ÇİZ =====
        # Polinomları ROI koordinat sisteminde çiz, sonra orijinal frame'e transform et
        self._draw_lane_boundaries(frame, left_fit, right_fit, M_roi_inv, y0, roi_w, roi_h)

        return frame, lane_info

    def _ensure_perspective(self, w, h):
        """
        Scale base perspective points to current resolution and compute homography.
        """
        if self.M is not None and self.M_inv is not None:
            return
        sx = float(w) / float(self.base_w)
        sy = float(h) / float(self.base_h)
        src = self.src_points_base.copy()
        dst = self.dst_points_base.copy()
        src[:, 0] *= sx
        src[:, 1] *= sy
        dst[:, 0] *= sx
        dst[:, 1] *= sy
        self.M = cv2.getPerspectiveTransform(src, dst)
        self.M_inv = cv2.getPerspectiveTransform(dst, src)

    def _binary_lane_mask(self, bgr):
        """
        ADIM 2: RENK + GRADIENT İLE ŞERİTLERİ ÇIKAR
        
        PROFESYONEL YOL ÇİZGİSİ TESPİTİ:
        - CLAHE ile kontrast iyileştirme (gölge/gece için)
        - HLS renk uzayında beyaz/sarı çizgi tespiti  
        - Sobel gradient ile kenar güçlendirme (yol çizgileri=güçlü kenarlar)
        - Morfolojik temizleme
        """
        h, w = bgr.shape[:2]

        # Step 1: CLAHE ile kontrast artırma (gölgeler ve karanlık için kritik)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)

        # Step 2: HLS renk uzayında beyaz/sarı çizgi tespiti
        hls = cv2.cvtColor(bgr, cv2.COLOR_BGR2HLS)
        h_ch = hls[:, :, 0]
        l_ch = hls[:, :, 1]
        s_ch = hls[:, :, 2]

        # Beyaz çizgi: yüksek parlaklık (L) + düşük doygunluk (S)
        white = np.zeros_like(l_ch, dtype=np.uint8)
        white[(l_ch > 200) & (s_ch < 30)] = 1

        # Sarı çizgi: sarı ton (H=15-35) + yüksek doygunluk (S>80)
        yellow = np.zeros_like(h_ch, dtype=np.uint8)
        yellow[(h_ch >= 15) & (h_ch <= 35) & (s_ch >= 80) & (l_ch >= 50)] = 1

        # Step 3: Sobel gradient (yol çizgileri güçlü dikey kenarlar oluşturur)
        sobelx = cv2.Sobel(enhanced, cv2.CV_64F, 1, 0, ksize=3)
        abs_sobelx = np.absolute(sobelx)
        scaled_sobel = np.uint8(255 * abs_sobelx / (np.max(abs_sobelx) + 1e-6))
        
        sobel_binary = np.zeros_like(scaled_sobel, dtype=np.uint8)
        sobel_binary[(scaled_sobel >= 25) & (scaled_sobel <= 150)] = 1

        # Step 4: Tüm tespitleri birleştir (RENK + GRADIENT)
        combined = np.zeros_like(gray, dtype=np.uint8)
        combined[(white == 1) | (yellow == 1) | (sobel_binary == 1)] = 1

        # Step 5: Morfolojik işlemler (gürültü temizleme + boşluk doldurma)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel, iterations=1)
        combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel, iterations=1)

        return combined

    def _fit_lanes(self, binary):
        """
        Stability-first lane fitting:
        - If we already have a fit: search around poly (fast + stable)
        - Else: full sliding window
        - Sanity checks: lane width and parallelism
        """
        margin = int(LANE_CONFIG.get("margin", 90))
        if self.left_fit_ema is not None and self.right_fit_ema is not None:
            fits = self._search_around_poly(binary, self.left_fit_ema, self.right_fit_ema, margin=margin)
            if fits is not None and self._sanity_check(binary.shape[1], binary.shape[0], fits[0], fits[1]):
                return fits

        fits = self._sliding_window_fit(binary)
        if fits is None:
            return None
        if not self._sanity_check(binary.shape[1], binary.shape[0], fits[0], fits[1]):
            return None
        return fits

    def _sliding_window_fit(self, binary):
        h, w = binary.shape
        histogram = np.sum(binary[h // 2 :, :], axis=0)

        midpoint = w // 2
        leftx_base = int(np.argmax(histogram[:midpoint]))
        rightx_base = int(np.argmax(histogram[midpoint:]) + midpoint)

        nwindows = int(LANE_CONFIG.get("nwindows", 9))
        margin = int(LANE_CONFIG.get("margin", 90))
        minpix = int(LANE_CONFIG.get("minpix", 50))
        window_height = int(h // nwindows)

        nonzero = binary.nonzero()
        nonzeroy = np.array(nonzero[0])
        nonzerox = np.array(nonzero[1])

        leftx_current = leftx_base
        rightx_current = rightx_base

        left_lane_inds = []
        right_lane_inds = []

        for window in range(nwindows):
            win_y_low = h - (window + 1) * window_height
            win_y_high = h - window * window_height

            win_xleft_low = leftx_current - margin
            win_xleft_high = leftx_current + margin
            win_xright_low = rightx_current - margin
            win_xright_high = rightx_current + margin

            good_left_inds = (
                (nonzeroy >= win_y_low)
                & (nonzeroy < win_y_high)
                & (nonzerox >= win_xleft_low)
                & (nonzerox < win_xleft_high)
            ).nonzero()[0]
            good_right_inds = (
                (nonzeroy >= win_y_low)
                & (nonzeroy < win_y_high)
                & (nonzerox >= win_xright_low)
                & (nonzerox < win_xright_high)
            ).nonzero()[0]

            left_lane_inds.append(good_left_inds)
            right_lane_inds.append(good_right_inds)

            if len(good_left_inds) > minpix:
                leftx_current = int(np.mean(nonzerox[good_left_inds]))
            if len(good_right_inds) > minpix:
                rightx_current = int(np.mean(nonzerox[good_right_inds]))

        left_lane_inds = np.concatenate(left_lane_inds) if left_lane_inds else np.array([])
        right_lane_inds = np.concatenate(right_lane_inds) if right_lane_inds else np.array([])

        if left_lane_inds.size < 300 or right_lane_inds.size < 300:
            return None

        leftx = nonzerox[left_lane_inds]
        lefty = nonzeroy[left_lane_inds]
        rightx = nonzerox[right_lane_inds]
        righty = nonzeroy[right_lane_inds]

        left_fit = np.polyfit(lefty, leftx, 2)
        right_fit = np.polyfit(righty, rightx, 2)

        return left_fit, right_fit

    def _search_around_poly(self, binary, left_fit, right_fit, margin=90):
        """
        Recovery/tracking: search lane pixels around previous polynomial.
        This is crucial for stability and preventing wild curves.
        """
        h, w = binary.shape
        nonzero = binary.nonzero()
        nonzeroy = np.array(nonzero[0])
        nonzerox = np.array(nonzero[1])

        left_x_pred = left_fit[0] * nonzeroy**2 + left_fit[1] * nonzeroy + left_fit[2]
        right_x_pred = right_fit[0] * nonzeroy**2 + right_fit[1] * nonzeroy + right_fit[2]

        left_inds = (nonzerox > (left_x_pred - margin)) & (nonzerox < (left_x_pred + margin))
        right_inds = (nonzerox > (right_x_pred - margin)) & (nonzerox < (right_x_pred + margin))

        leftx = nonzerox[left_inds]
        lefty = nonzeroy[left_inds]
        rightx = nonzerox[right_inds]
        righty = nonzeroy[right_inds]

        if leftx.size < 200 or rightx.size < 200:
            return None

        try:
            new_left = np.polyfit(lefty, leftx, 2)
            new_right = np.polyfit(righty, rightx, 2)
        except Exception:
            return None
        return new_left, new_right

    def _sanity_check(self, w, h, left_fit, right_fit):
        """
        Prevent off-road / insane curves:
        - lane width must be plausible at bottom
        - left/right curvature should be similar (roughly parallel)
        """
        y = h - 1
        left_x = left_fit[0] * y**2 + left_fit[1] * y + left_fit[2]
        right_x = right_fit[0] * y**2 + right_fit[1] * y + right_fit[2]
        if not np.isfinite(left_x) or not np.isfinite(right_x):
            return False
        lane_w = right_x - left_x
        if lane_w < 0.35 * w or lane_w > 0.95 * w:
            return False
        # curvature similarity
        if abs(left_fit[0] - right_fit[0]) > 0.002:
            return False
        return True

    def _draw_lane_boundaries(self, frame, left_fit, right_fit, M_roi_inv, y0, roi_w, roi_h):
        """
        ADIM 5: SONUÇLARI VİDEYA GERİ ÇİZ
        
        Polinomları bird-eye space'den orijinal frame'e transform et ve çiz.
        """
        # Generate full-height polynomial in bird-eye space
        ploty = np.linspace(0, roi_h - 1, roi_h)

        leftx = left_fit[0] * ploty**2 + left_fit[1] * ploty + left_fit[2]
        rightx = right_fit[0] * ploty**2 + right_fit[1] * ploty + right_fit[2]
        leftx = np.clip(leftx, 0, roi_w - 1)
        rightx = np.clip(rightx, 0, roi_w - 1)

        left_pts = np.vstack([leftx, ploty]).T.astype(np.int32)
        right_pts = np.vstack([rightx, ploty]).T.astype(np.int32)

        # Warp back to ROI frame perspective
        left_pts_roi = cv2.perspectiveTransform(left_pts.reshape(-1, 1, 2).astype(np.float32), M_roi_inv).astype(np.int32)
        right_pts_roi = cv2.perspectiveTransform(right_pts.reshape(-1, 1, 2).astype(np.float32), M_roi_inv).astype(np.int32)
        
        # Transform ROI coordinates to full frame coordinates
        left_pts_roi[:, 0, 1] += y0
        right_pts_roi[:, 0, 1] += y0

        color = tuple(LANE_CONFIG.get("lane_color", (255, 255, 255)))
        thickness = int(LANE_CONFIG.get("lane_thickness", 6))

        cv2.polylines(frame, [left_pts_roi.reshape(-1, 2)], False, color, thickness)
        cv2.polylines(frame, [right_pts_roi.reshape(-1, 2)], False, color, thickness)

        # Optional fill (disabled by default to satisfy overlay removal)
        if bool(LANE_CONFIG.get("draw_lane_fill", False)):
            pts = np.vstack([left_pts, right_pts[::-1]])
            pts_roi = cv2.perspectiveTransform(pts.reshape(-1, 1, 2).astype(np.float32), M_roi_inv).astype(np.int32)
            pts_roi[:, 0, 1] += y0
            overlay = frame.copy()
            cv2.fillPoly(overlay, [pts_roi.reshape(-1, 2)], (0, 255, 0))
            cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)

        # Optional center line (disabled by default to satisfy overlay removal)
        if bool(LANE_CONFIG.get("draw_center_line", False)):
            centerx = (leftx + rightx) / 2.0
            center_pts = np.vstack([centerx, ploty]).T.astype(np.int32)
            center_roi = cv2.perspectiveTransform(center_pts.reshape(-1, 1, 2).astype(np.float32), M_roi_inv).astype(np.int32)
            center_roi[:, 0, 1] += y0
            cv2.polylines(frame, [center_roi.reshape(-1, 2)], False, (0, 255, 0), 2)

    @staticmethod
    def _ema(prev, new, alpha):
        """Exponential Moving Average: Basit ve hızlı zamansal filtreleme."""
        if prev is None:
            return new
        return (1 - alpha) * prev + alpha * new
    
    @staticmethod
    def _init_kalman():
        """Kalman Filter başlat: 3 state (a, b, c) için polynomial coefficients."""
        kf = cv2.KalmanFilter(3, 3)
        kf.measurementMatrix = np.eye(3, dtype=np.float32)
        kf.transitionMatrix = np.eye(3, dtype=np.float32)
        kf.processNoiseCov = 0.03 * np.eye(3, dtype=np.float32)
        kf.measurementNoiseCov = 0.1 * np.eye(3, dtype=np.float32)
        kf.errorCovPost = np.eye(3, dtype=np.float32)
        return kf
    
    @staticmethod
    def _kalman_update(kf, measurement):
        """Kalman Filter ile polynomial coefficients'leri güncelle."""
        if kf.statePre is None or np.all(kf.statePre == 0):
            kf.statePre = measurement.astype(np.float32).reshape(3, 1)
            kf.statePost = measurement.astype(np.float32).reshape(3, 1)
            return measurement
        
        kf.predict()
        kf.correct(measurement.astype(np.float32).reshape(3, 1))
        return kf.statePost.flatten()

