"""
Lane Detector - Hough Transform Legacy Method

KLASIK ŞERIT TESPITI PIPELINE:
1. Kenar Tespit: GaussianBlur + Grayscale + Canny
2. İlgili Bölge (ROI): Polygon mask ile sadece yol bölgesi
3. Hough Lines: HoughLinesP ile doğru segmentler
4. Sol/Sağ Ayrımı: Eğime göre (slope < 0 sol, slope > 0 sağ)
5. Gürültü Ayıklama: Z-score ile uç değerleri filtrele
6. Ortalama Eğim/Kesişim: Her şerit için tek bir çizgi
7. Şerit Koordinatları: y = mx + c'den (x1,y1), (x2,y2) hesapla
8. Merkez ve Yön: Lane center offset ve heading angle

Bu yöntem CPU'da hızlı, basit ve çoğu videoda güvenilir çalışır.

Author: ADAS v2 Project
License: Academic Use
"""

import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class LaneInfo:
    """Lane detection sonuçları."""
    detected: bool = False
    confidence: float = 0.0
    offset_px: float = 0.0
    offset_m: float = 0.0
    heading_deg: float = 0.0
    left_line: Optional[Tuple[Tuple[int, int], Tuple[int, int]]] = None  # ((x1,y1), (x2,y2))
    right_line: Optional[Tuple[Tuple[int, int], Tuple[int, int]]] = None
    center_line: Optional[Tuple[Tuple[int, int], Tuple[int, int]]] = None


class LaneDetectorHough:
    """
    Hough Transform tabanlı klasik şerit tespit modülü.
    
    Bu yaklaşım sliding window yerine Canny + HoughLinesP + slope-based separation kullanır.
    Basit, hızlı ve çoğu videoda güvenilir sonuçlar verir.
    """
    
    def __init__(self, config: Dict):
        """
        Args:
            config: Lane detection konfigürasyonu
                - roi_polygon: [[x_ratio, y_ratio], ...] (0-1 arası normalize)
                - canny_low: Canny alt eşik
                - canny_high: Canny üst eşik
                - hough_threshold: Hough min oylar
                - hough_min_line_len: Minimum çizgi uzunluğu
                - hough_max_line_gap: Maximum çizgi boşluğu
                - min_slope: Minimum kabul edilebilir eğim (gürültü için)
                - max_slope: Maximum kabul edilebilir eğim
                - z_score_threshold: Gürültü ayıklama için z-score eşiği
                - xm_per_pix: Metre/piksel dönüşümü (x ekseni)
                - single_lane_offset_ratio: Tek şerit durumunda varsayılan offset (genişliğin oranı)
        """
        self.config = config
        self.frame_width = None
        self.frame_height = None
        self.roi_polygon = None  # Piksel koordinatlarında
        
        # Temporal smoothing için önceki değerleri tut
        self.prev_left_line = None
        self.prev_right_line = None
        self.prev_offset = 0.0
        self.prev_heading = 0.0
        self.frames_without_detection = 0
        
    def process(self, frame: np.ndarray) -> Tuple[np.ndarray, LaneInfo]:
        """
        Ana işlem fonksiyonu: Frame'den şerit tespiti yap.
        
        Args:
            frame: BGR formatında input frame
            
        Returns:
            (frame, lane_info): İşlenmiş frame ve şerit bilgisi
        """
        if self.frame_width is None:
            self.frame_height, self.frame_width = frame.shape[:2]
            self._init_roi_polygon()
        
        lane_info = LaneInfo()
        
        # 1. KENAR TESPİT: GaussianBlur + Gray + Canny
        edges = self._kenar_tespit(frame)
        
        # 2. İLGİLİ BÖLGE: ROI polygon mask
        masked_edges = self._ilgili_bolge(edges)
        
        # 3. HOUGH LINES: Doğru segmentlerini bul
        lines = cv2.HoughLinesP(
            masked_edges,
            rho=self.config.get('hough_rho', 1),
            theta=np.pi / 180,
            threshold=self.config.get('hough_threshold', 50),
            minLineLength=self.config.get('hough_min_line_len', 50),
            maxLineGap=self.config.get('hough_max_line_gap', 150)
        )
        
        if lines is None or len(lines) == 0:
            # Şerit bulunamadı: önceki değerleri hold et
            self.frames_without_detection += 1
            if self.frames_without_detection < 10:  # 10 frame'e kadar hold
                lane_info.detected = False
                lane_info.confidence = 0.2
                lane_info.offset_px = self.prev_offset
                lane_info.heading_deg = self.prev_heading
                lane_info.left_line = self.prev_left_line
                lane_info.right_line = self.prev_right_line
            return frame, lane_info
        
        # 4. SOL/SAĞ ŞERİT TESPITI: Eğime göre ayır
        left_lines, right_lines = self._sol_sag_serit_tespiti(lines)
        
        # 5. GÜRÜLTÜ AYIKLA: Z-score ile uç değerleri at
        left_lines = self._gurultu_ayikla(left_lines)
        right_lines = self._gurultu_ayikla(right_lines)
        
        # 6. ORTALAMA EĞİM/KESİŞİM: Her şerit için tek bir çizgi
        left_avg = self._ortalama_egim_kesisim_hesapla(left_lines)
        right_avg = self._ortalama_egim_kesisim_hesapla(right_lines)
        
        # 7. ŞERİT KOORDİNATLARI: (x1,y1), (x2,y2) hesapla
        left_line_coords = None
        right_line_coords = None
        
        y1 = self.frame_height  # Alt
        y2 = int(self.frame_height * 0.6)  # Orta-üst (ROI'nin üst sınırı civarı)
        
        if left_avg is not None:
            left_line_coords = self._serit_koordinatlari(left_avg, y1, y2)
            self.prev_left_line = left_line_coords
        else:
            left_line_coords = self.prev_left_line
            
        if right_avg is not None:
            right_line_coords = self._serit_koordinatlari(right_avg, y1, y2)
            self.prev_right_line = right_line_coords
        else:
            right_line_coords = self.prev_right_line
        
        # 8. MERKEZ VE YÖN: Offset ve heading hesapla
        offset_px, heading_deg, center_line = self._merkezve_yon_hesapla(
            left_line_coords, right_line_coords, y1, y2
        )
        
        # 9. CONFİDENCE: Her iki şerit bulunduysa yüksek, tek şerit varsa orta
        confidence = 0.0
        if left_avg is not None and right_avg is not None:
            confidence = 0.9
        elif left_avg is not None or right_avg is not None:
            confidence = 0.6
        else:
            confidence = 0.2
        
        # 10. SONUÇLARI DOLDUR
        lane_info.detected = (left_avg is not None or right_avg is not None)
        lane_info.confidence = confidence
        lane_info.offset_px = offset_px
        lane_info.offset_m = offset_px * self.config.get('xm_per_pix', 3.7 / 700)
        lane_info.heading_deg = heading_deg
        lane_info.left_line = left_line_coords
        lane_info.right_line = right_line_coords
        lane_info.center_line = center_line
        
        # Temporal smoothing için kaydet
        self.prev_offset = offset_px
        self.prev_heading = heading_deg
        self.frames_without_detection = 0
        
        return frame, lane_info
    
    def _init_roi_polygon(self):
        """ROI polygon'u normalize oranlardan piksel koordinatlarına çevir."""
        roi_ratios = self.config.get('roi_polygon', [
            [0.1, 1.0],   # Sol alt
            [0.45, 0.6],  # Sol üst
            [0.55, 0.6],  # Sağ üst
            [0.9, 1.0]    # Sağ alt
        ])
        
        self.roi_polygon = np.array([
            [int(x * self.frame_width), int(y * self.frame_height)]
            for x, y in roi_ratios
        ], dtype=np.int32)
    
    def _kenar_tespit(self, frame: np.ndarray) -> np.ndarray:
        """
        ADIM 1: Kenar tespiti (Canny).
        
        Args:
            frame: BGR input
            
        Returns:
            edges: Binary edge map
        """
        # Gaussian blur ile gürültüyü azalt
        blurred = cv2.GaussianBlur(frame, (5, 5), 0)
        
        # Grayscale'e çevir
        gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
        
        # Canny edge detection
        canny_low = self.config.get('canny_low', 50)
        canny_high = self.config.get('canny_high', 150)
        edges = cv2.Canny(gray, canny_low, canny_high)
        
        return edges
    
    def _ilgili_bolge(self, edges: np.ndarray) -> np.ndarray:
        """
        ADIM 2: ROI polygon mask uygula.
        
        Args:
            edges: Binary edge map
            
        Returns:
            masked: ROI dışındaki pikseller sıfırlanmış edge map
        """
        mask = np.zeros_like(edges)
        cv2.fillPoly(mask, [self.roi_polygon], 255)
        masked = cv2.bitwise_and(edges, mask)
        return masked
    
    def _sol_sag_serit_tespiti(
        self, lines: np.ndarray
    ) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]]]:
        """
        ADIM 4: Çizgileri eğime göre sol/sağ şerite ayır.
        
        Args:
            lines: HoughLinesP çıktısı [[x1, y1, x2, y2], ...]
            
        Returns:
            (left_lines, right_lines): Her biri [(slope, intercept), ...] listesi
        """
        left_lines = []
        right_lines = []
        
        min_slope = self.config.get('min_slope', 0.3)
        max_slope = self.config.get('max_slope', 3.0)
        
        for line in lines:
            x1, y1, x2, y2 = line[0]
            
            # Slope hesapla
            if x2 - x1 == 0:
                continue  # Dikey çizgi, atla
            
            slope = (y2 - y1) / (x2 - x1)
            intercept = y1 - slope * x1
            
            # Çok yatay veya çok dik çizgileri atla
            if abs(slope) < min_slope or abs(slope) > max_slope:
                continue
            
            # Sol şerit: negatif slope (sola gidiyor)
            # Sağ şerit: pozitif slope (sağa gidiyor)
            if slope < 0:
                left_lines.append((slope, intercept))
            else:
                right_lines.append((slope, intercept))
        
        return left_lines, right_lines
    
    def _gurultu_ayikla(self, lines: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        """
        ADIM 5: Z-score ile uç değerleri filtrele.
        
        Args:
            lines: [(slope, intercept), ...]
            
        Returns:
            filtered: Gürültüsüz çizgiler
        """
        if len(lines) < 3:
            return lines  # Çok az çizgi varsa filtreleme yapma
        
        slopes = np.array([s for s, _ in lines])
        intercepts = np.array([i for _, i in lines])
        
        # Z-score hesapla
        z_threshold = self.config.get('z_score_threshold', 2.0)
        
        slope_mean = np.mean(slopes)
        slope_std = np.std(slopes)
        intercept_mean = np.mean(intercepts)
        intercept_std = np.std(intercepts)
        
        filtered = []
        for slope, intercept in lines:
            z_slope = abs((slope - slope_mean) / (slope_std + 1e-6))
            z_intercept = abs((intercept - intercept_mean) / (intercept_std + 1e-6))
            
            if z_slope < z_threshold and z_intercept < z_threshold:
                filtered.append((slope, intercept))
        
        return filtered if len(filtered) > 0 else lines
    
    def _ortalama_egim_kesisim_hesapla(
        self, lines: List[Tuple[float, float]]
    ) -> Optional[Tuple[float, float]]:
        """
        ADIM 6: Ortalama eğim ve kesişim hesapla.
        
        Args:
            lines: [(slope, intercept), ...]
            
        Returns:
            (avg_slope, avg_intercept) veya None
        """
        if len(lines) == 0:
            return None
        
        slopes = np.array([s for s, _ in lines])
        intercepts = np.array([i for _, i in lines])
        
        avg_slope = np.mean(slopes)
        avg_intercept = np.mean(intercepts)
        
        return (avg_slope, avg_intercept)
    
    def _serit_koordinatlari(
        self, line: Tuple[float, float], y1: int, y2: int
    ) -> Tuple[Tuple[int, int], Tuple[int, int]]:
        """
        ADIM 7: y = mx + c'den (x1, y1), (x2, y2) hesapla.
        
        Args:
            line: (slope, intercept)
            y1: Alt y koordinatı
            y2: Üst y koordinatı
            
        Returns:
            ((x1, y1), (x2, y2))
        """
        slope, intercept = line
        
        # x = (y - c) / m
        x1 = int((y1 - intercept) / slope)
        x2 = int((y2 - intercept) / slope)
        
        # Frame sınırları içinde tut
        x1 = np.clip(x1, 0, self.frame_width - 1)
        x2 = np.clip(x2, 0, self.frame_width - 1)
        
        return ((x1, y1), (x2, y2))
    
    def _merkezve_yon_hesapla(
        self,
        left_line: Optional[Tuple[Tuple[int, int], Tuple[int, int]]],
        right_line: Optional[Tuple[Tuple[int, int], Tuple[int, int]]],
        y1: int,
        y2: int
    ) -> Tuple[float, float, Optional[Tuple[Tuple[int, int], Tuple[int, int]]]]:
        """
        ADIM 8: Şeritlerin merkezi, offset ve heading hesapla.
        
        Args:
            left_line: Sol şerit koordinatları
            right_line: Sağ şerit koordinatları
            y1: Alt y
            y2: Üst y
            
        Returns:
            (offset_px, heading_deg, center_line)
        """
        vehicle_center_x = self.frame_width / 2.0
        single_lane_offset_ratio = self.config.get('single_lane_offset_ratio', 0.15)
        
        # HER İKİ ŞERİT VARSA: ortalarını al
        if left_line is not None and right_line is not None:
            # Alt noktalarda merkez
            left_x1 = left_line[0][0]
            right_x1 = right_line[0][0]
            lane_center_x1 = (left_x1 + right_x1) / 2.0
            
            # Üst noktalarda merkez
            left_x2 = left_line[1][0]
            right_x2 = right_line[1][0]
            lane_center_x2 = (left_x2 + right_x2) / 2.0
            
            # Offset: alt noktadaki merkez - araç merkezi
            offset_px = lane_center_x1 - vehicle_center_x
            
            # Heading: merkez çizgisinin açısı
            dx = lane_center_x1 - lane_center_x2
            dy = y1 - y2
            heading_deg = np.degrees(np.arctan2(dx, dy))
            
            # Merkez çizgisi
            center_line = (
                (int(lane_center_x1), y1),
                (int(lane_center_x2), y2)
            )
            
        # SADECE SOL ŞERİT VARSA: sağda varsayılan genişlik ekle
        elif left_line is not None:
            left_x1 = left_line[0][0]
            left_x2 = left_line[1][0]
            
            offset_estimate = self.frame_width * single_lane_offset_ratio
            lane_center_x1 = left_x1 + offset_estimate
            lane_center_x2 = left_x2 + offset_estimate
            
            offset_px = lane_center_x1 - vehicle_center_x
            
            dx = lane_center_x1 - lane_center_x2
            dy = y1 - y2
            heading_deg = np.degrees(np.arctan2(dx, dy))
            
            center_line = (
                (int(lane_center_x1), y1),
                (int(lane_center_x2), y2)
            )
            
        # SADECE SAĞ ŞERİT VARSA: solda varsayılan genişlik ekle
        elif right_line is not None:
            right_x1 = right_line[0][0]
            right_x2 = right_line[1][0]
            
            offset_estimate = self.frame_width * single_lane_offset_ratio
            lane_center_x1 = right_x1 - offset_estimate
            lane_center_x2 = right_x2 - offset_estimate
            
            offset_px = lane_center_x1 - vehicle_center_x
            
            dx = lane_center_x1 - lane_center_x2
            dy = y1 - y2
            heading_deg = np.degrees(np.arctan2(dx, dy))
            
            center_line = (
                (int(lane_center_x1), y1),
                (int(lane_center_x2), y2)
            )
            
        # HİÇ ŞERİT YOK: offset ve heading sıfır
        else:
            offset_px = 0.0
            heading_deg = 0.0
            center_line = None
        
        return offset_px, heading_deg, center_line

