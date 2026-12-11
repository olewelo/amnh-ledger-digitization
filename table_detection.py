"""
AMNH Ledger Digitization - Table Detection Pipeline
==================================================

Automated detection of table grids and extraction of individual cells 
from the AMNH Invertebrates ledger books.

This module provides the complete pipeline for processing ledger page scans:
1. Page splitting (double-page → left/right)
2. Skew detection and correction
3. Table boundary detection with fallback methods
4. Grid detection with fixed 26-row structure
5. Cell extraction with text-aware boundary expansion

Author: Ole Siever
Date: November 2025
"""

import cv2
import numpy as np
import math
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
import json
from dataclasses import dataclass
import logging


@dataclass
class TableDetectionResult:
    """
    Container for results from table detection on a single page.
    
    Attributes:
        filename: Name of the processed image file
        success: Whether processing completed successfully
        error_message: Error description if processing failed
        split_x: X-coordinate where page was split into left/right
        left_skew: Detected skew angle for left page (degrees)
        right_skew: Detected skew angle for right page (degrees)
        left_grid_size: Grid dimensions (rows, columns) for left page
        right_grid_size: Grid dimensions (rows, columns) for right page
        left_cells: Cell bounding boxes for left page as (x1, y1, x2, y2)
        right_cells: Cell bounding boxes for right page as (x1, y1, x2, y2)
        left_used_fallback: Whether fallback detection was used for left page
        right_used_fallback: Whether fallback detection was used for right page
        processing_time: Time taken to process the page (seconds)
    """
    filename: str
    success: bool
    error_message: Optional[str] = None
    
    # Page-level results
    split_x: Optional[int] = None
    left_skew: Optional[float] = None
    right_skew: Optional[float] = None
    
    # Grid results
    left_grid_size: Optional[Tuple[int, int]] = None 
    right_grid_size: Optional[Tuple[int, int]] = None
    left_cells: Optional[List[Tuple[int, int, int, int]]] = None
    right_cells: Optional[List[Tuple[int, int, int, int]]] = None
    
    # Processing metadata
    left_used_fallback: bool = False
    right_used_fallback: bool = False
    processing_time: Optional[float] = None


class LedgerTableDetector:
    """
    Main class for detecting table grids.
    
    The detector is specifically designed for the AMNH Invertebrate double-page ledger spreads with:
    - Consistent table structure (26 rows expected on every page)
    - Potential page skews from scanning
    - Variable image quality
    
    Parameters:
        center_window_ratio (float): Fraction of image width to search for page split (default: 0.10)
        use_contour_fallback (bool): Whether to use contour-based detection as fallback (default: True)  
        h_thresh_frac (float): Minimum threshold for horizontal line detection (default: 0.10)
        max_skew_deg (float): Maximum expected page rotation in degrees, preventing overcorrection (default: 15)
    """
    
    def __init__(self, 
                 center_window_ratio: float = 0.10,
                 use_contour_fallback: bool = True,
                 h_thresh_frac: float = 0.10,
                 max_skew_deg: float = 15):
        """
        Initialize the ledger table detector.
        
        Args:
            center_window_ratio: Width fraction around image center to search for page split
            use_contour_fallback: Whether to use contour-based detection as fallback
            h_thresh_frac: Minimum threshold for detecting horizontal table lines
            max_skew_deg: Maximum rotation angle to consider valid (prevents over-correction)
        """
        self.center_window_ratio = center_window_ratio
        self.use_contour_fallback = use_contour_fallback
        self.h_thresh_frac = h_thresh_frac
        self.max_skew_deg = max_skew_deg

        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)


    #### ----- Processing Functions: General Helper Functions ----- ####
    
    def _get_line_kernel(self, orientation: str, size: int) -> np.ndarray:
        """
        Create morphological kernel for line detection.
        
        Generates rectangular kernels optimized for detecting either horizontal
        or vertical lines in binarized image. These kernels are used in morphological
        operations to enhance line features while suppressing other structures.
        
        Args:
            orientation: Either 'horizontal' or 'vertical'
            size: Length of the kernel in pixels
            
        Returns:
            OpenCV structuring element for morphological operations
            - Horizontal: (size, 1) rectangle - detects horizontal lines
            - Vertical: (1, size) rectangle - detects vertical lines
        """
        if orientation == 'horizontal':
            # Wide, thin kernel detects horizontal lines
            return cv2.getStructuringElement(cv2.MORPH_RECT, (size, 1))
        else:
            # Tall, thin kernel detects vertical lines
            return cv2.getStructuringElement(cv2.MORPH_RECT, (1, size))
    

    def _standard_binarize(self, img: np.ndarray) -> np.ndarray:
        """
        Apply consistent binarization throughout pipeline.

        Uses adaptive thresholding to convert grayscale image to binary, and inverts it. Works better than one
        global threshold for images with uneven lighting or contrast variations, like these scans. 

        Args:
            img: Input grayscale image
        
        Returns:
            Binary image where text/lines are white (255) and background is black (0)
        """

        return cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_MEAN_C, 
                                     cv2.THRESH_BINARY_INV, 15, 10)
    

    def _smooth_1d(self, arr: np.ndarray, k: int = 9) -> np.ndarray:
        """
        Smooth 1D projection array to reduce noise in line detection.
        
        Applies a simple moving average filter to the input array to reduce small fluctuations and noise.
        Especially for more faint or broken lines this can help with detection.

        Args:
            arr: Input 1D array (row or column projection)
            k: Kernel size for smoothing (odd integer, default is 9)
        
        Returns:
            Smoothed array of same length as input
        """
        k = max(1, int(k) | 1)  # Ensure odd number, and at least 1
        ker = np.ones(k, dtype=np.float32) / k
        return np.convolve(arr.astype(np.float32), ker, mode='same')
    
    def _find_lines_from_projection(self, proj: np.ndarray, thresh_frac: float = 0.25, min_gap: int = 8) -> List[int]:
        """
        Extract line positions from 1D projection using peak detection.
        
        Finds table lines by analyzing the sum of pixels along rows (or columns) after smoothing.
        Strong lines create peaks in the projection profile that this function detects based on a set threshold (thresh_frac).

        Args:
            proj: 1D projection array (sum of pixels along one axis)
            thresh_frac: Minimum peak height as fraction of maximum (0.0-1.0)
            min_gap: Minimum distance between detected lines in pixels

        Returns:
            List of line positions (pixel coordinates) sorted in ascending order
        """
        if proj.size == 0:
            return []

        # Smooth projection to reduce noise 
        sm = self._smooth_1d(proj, k=9)

        # Thresholding to find strong peaks
        thr = float(sm.max()) * float(thresh_frac)

        # Find all pixels above threshold
        mask = sm >= thr
        lines = []
        
        # Find connected components in the mask
        i, n = 0, len(mask)
        while i < n:
            if mask[i]:
                j = i
                while j < n and mask[j]:
                    j += 1
                seg = sm[i:j]
                idx = np.arange(i, j)
                center = int(np.round(np.average(idx, weights=seg))) if seg.sum() > 0 else (i + j) // 2
                if lines and center - lines[-1] < min_gap:
                    lines[-1] = int((lines[-1] + center) // 2)
                else:
                    lines.append(center)
                i = j
            else:
                i += 1
        return lines


    #### ----- Processing Functions: Page Splitting, Skew Estimation and Skew Correction ----- ####
    
    def _auto_split_pages(self, gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int]:
        """
        Split page scan into left and right pages.

        Finds split position by locating the vertical binding area with least ink density near image center.
        Args:
            gray: Grayscale image of the full double-page scan


        Returns:
            left_page: Left page crop
            right: Right page crop
            split_x: X-coordinate of the split position
        """
        h, w = gray.shape
        column_ink = np.sum(255 - gray, axis=0)
        mid = w // 2
        half_win = int((w * self.center_window_ratio) / 2)
        lo = max(0, mid - half_win)
        hi = min(w, mid + half_win)
        rel_idx = int(np.argmin(column_ink[lo:hi]))
        split_x = lo + rel_idx
        left = gray[:, :split_x]
        right = gray[:, split_x:]

        return left, right, split_x


    def _estimate_skew_angle(self, gray: np.ndarray) -> float:
        """
        Estimate page skew angle using Hough line detection.

        Detects straight lines in the image and calculates their angles to estimate overall skew.

        Args:
            gray: Input grayscale page image

        Returns:
            Estimated skew angle in degrees. Positive values indicate clockwise rotation.
        """
        img = self._standard_binarize(gray)
        img = cv2.medianBlur(img, 3)
        edges = cv2.Canny(img, 50, 150, apertureSize=3)
        lines = cv2.HoughLinesP(edges, 1, np.pi/180.0, 100, 
                                minLineLength=max(gray.shape)//6, maxLineGap=10)
        
        if lines is None:
            return 0.0
        
        angles = []
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            dx, dy = (x2 - x1), (y2 - y1)
            if dx == 0:
                continue
            angle = math.degrees(math.atan2(dy, dx))
            a = ((angle + 90) % 180) - 90
            if abs(a) <= self.max_skew_deg or abs(abs(a) - 180) <= self.max_skew_deg:
                if a > 90: a -= 180
                if a < -90: a += 180
                angles.append(a)

        if not angles:
            return 0.0
        
        return float(np.median(np.array(angles)))


    def _rotate_image_keep_size(self, gray: np.ndarray, angle_deg: float) -> np.ndarray:
        """Rotate image while keeping original dimensions."""
        h, w = gray.shape
        M = cv2.getRotationMatrix2D((w/2, h/2), angle_deg, 1.0)
        return cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_LINEAR, 
                            borderMode=cv2.BORDER_REPLICATE)


    #### ----- Processing Functions: Table Bounds Detection (Projection-based Main & Contour-based Fallback) ----- ####
    
    def _detect_table_bounds_projection(self, gray: np.ndarray) -> Tuple[int, int, int, int]:
        """
        Primary method: Detect table boundaries using morphological projection analysis.
        
        Enhances horizontal and vertical lines using morphological operations, then analyzes their
        distribution to find the table boundaries. This method is generally more robust than contour-based detection,
        so long as the table lines are reasonably visible.
        
        Args:
            gray: Input page image (skew-corrected)
        
        Returns:
            Tuple of (left, top, right, bottom) coordinates defining table bounds
        """
        h, w = gray.shape
        binary = self._standard_binarize(gray)
        
        # HORIZONTAL:
        horizontal_kernel = self._get_line_kernel('horizontal', 50)
        horizontal_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horizontal_kernel)
        horizontal_projection = np.sum(horizontal_lines, axis=1)
        
        # Skipping header area in top 10%:
        search_start = int(h * 0.1)
        strong_lines = np.where(horizontal_projection[search_start:] > w * 0.15)[0] + search_start
        
        # If enough strong lines found, use their extent; else use defaults
        if len(strong_lines) > 5:
            top = max(0, strong_lines[0] - 20)
            bottom = min(h, strong_lines[-1] + 30)
        else:
            top = int(h * 0.15)
            bottom = int(h * 0.85)
        
        # VERTICAL:
        vertical_kernel = self._get_line_kernel('vertical', 30)
        vertical_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vertical_kernel)
        vertical_projection = np.sum(vertical_lines, axis=0)
        
        strong_v = np.where(vertical_projection > h * 0.1)[0]
        
        # If enough strong lines found, use their extent; else use defaults
        if len(strong_v) > 2:
            left = max(0, strong_v[0] - 20)
            right = min(w, strong_v[-1] + 20)
        else:
            left = int(w * 0.1)
            right = int(w * 0.9)

        # Minimum sizes:
        if bottom - top < h * 0.3:
            top, bottom = int(h * 0.15), int(h * 0.85)
        if right - left < w * 0.5:
            left, right = int(w * 0.1), int(w * 0.9)
        
        return left, top, right, bottom


    def _detect_table_bounds_contour(self, gray: np.ndarray) -> Tuple[int, int, int, int]:
        """
        Fallback method: Detect table boundaries using contour analysis.

        In case morphological projection fails (e.g. when table lines are very faint), this method
        finds the largest contour in the image, assuming it represents the table area. When the 
        projection method returns an unreasonably small area, this method is used instead.

        Args:
            gray: Input page image (skew-corrected)
        
        Returns:
            Tuple of (left, top, right, bottom) coordinates defining table bounds
        """
        # Edge-based preprocessing
        binv = self._standard_binarize(gray)
        edges = cv2.Canny(binv, 50, 150)
        
        # Connect nearby edges to form coherent regions
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        mask = cv2.dilate(edges, kernel, iterations=1)
        
        # Find contours (i.e. connected components)
        cnts = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnts = cnts[0] if len(cnts) == 2 else cnts[1]
        
        # If no contours found, return default bounds
        if not cnts:
            h, w = gray.shape
            return int(w * 0.1), int(h * 0.15), int(w * 0.9), int(h * 0.85)
        
        # Find largest contour and its bounding box
        cnt = max(cnts, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(cnt)
        
        # Return bounding box coordinates
        return x, y, x+w, y+h


    #### ----- Processing Functions: Validate and Fix Row Spacing ----- ####
    
    def _validate_row_spacing(self, row_lines: List[int], image_height: int) -> bool:
        """
        Validate that row spacing looks reasonable and is uniform.
        
        Checks the distribution of gaps between consecutive rows to ensure they are consistent. Rejects
        detections with very irregular spacing, small gaps, or extreme outliers — which would indicate detection errors.

        Args:
            row_lines: List of detected row line y-positions
            image_height: Height of the image (for expected gap calculations)

        Returns:
            True if spacing is valid, False if irregularities are detected
        """
        if len(row_lines) < 3:
            return True
        
        # Calculate gaps between consecutive rows
        distances = [row_lines[i+1] - row_lines[i] for i in range(len(row_lines)-1)]
        mean_distance = np.mean(distances)
        std_distance = np.std(distances)
        min_distance = np.min(distances)
        
        # 1. Checking for unusually high variation coefficient (std/mean)
        cv = std_distance / mean_distance if mean_distance > 0 else 0
        if cv > 0.4:
            self.logger.warning(f"High variation coefficient detected: {cv:.2f}")
            return False
        
        # 2. Checking for unusually small row gaps (likely misplaced lines)
        expected_min = image_height / 50
        if min_distance < expected_min:
            self.logger.warning(f"Very small row gap detected: {min_distance:.1f}px")
            return False
        
        # 3. Checking for any extreme outliers in gap sizes
        for i, dist in enumerate(distances):
            if dist > 3 * mean_distance or dist < mean_distance / 3:
                self.logger.warning(f"Extreme outlier at row {i}: {dist:.1f}px vs mean {mean_distance:.1f}px")
                return False
            
        return True


    def _fix_uniform_spacing(self, row_lines: List[int], expected_rows: int = 26) -> List[int]:
        """
        Replace detected row positions with perfectly uniform spacing.
        
        When row detection fails or spacing is invalid, this function generates evenly spaced
        row positions across the entire table height (between the first and last detected boundary).

        Args:
            row_lines: Currently detected row positions (used for boundaries, as top and bottom are usually well detected)
            expected_rows: Number of rows to generate (default: 26, since that is uniform across all pages)

        Returns:
            List of uniformly spaced row positions
        """
        if len(row_lines) < 2:
            return row_lines
        
        # Using uniform spacing between detected table boundaries:
        return np.linspace(row_lines[0], row_lines[-1], expected_rows + 1).astype(int).tolist()


    #### ----- Grid Detection: Right Pages (Fixed Row Count) ----- ####

    def _detect_table_grid_with_fixed_rows(self, table_gray: np.ndarray, expected_rows: int = 26) -> Dict:
        """
        Detect table grid with fixed row count enforcement for right pages.
        
        Main grid detection function that combines morphological line detection with
        fixed row count enforcement. Ensures exactly 26 `expected_rows` rows are detected, preventing
        under- and over-detection and limiting errors.

        Args:
            table_gray: Grayscale cropped image of the right table area
            expected_rows: Number of rows to enforce (default: 26, as in the AMNH ledger tables)

        Returns:
            Dictionary with 'row_lines' and 'col_lines' lists of detected line positions
        """
        h, w = table_gray.shape
        binv = self._standard_binarize(table_gray)
        
        # 1. HORIZONTAL MORPHOLOGICAL LINE DETECTION
        hker = self._get_line_kernel('horizontal', 22)
        hlines = cv2.morphologyEx(binv, cv2.MORPH_OPEN, hker)
        
        # Strengthen detected lines and close gaps
        hlines = cv2.dilate(hlines, self._get_line_kernel('horizontal', 5), 1)
        hlines_closed = cv2.morphologyEx(hlines, cv2.MORPH_CLOSE, 
                                    self._get_line_kernel('horizontal', 80), 1)
        
        # Project to 1D and find line positions
        h_proj = np.sum(hlines_closed, axis=1)
        detected_rows = self._find_lines_from_projection(h_proj, thresh_frac=self.h_thresh_frac, min_gap=12)
        
        # 2. CHECK ROW COUNT
        # If too few rows detected, use uniform spacing:
        if len(detected_rows) < expected_rows * 0.7:
            self.logger.warning(f"Only detected {len(detected_rows)} rows, expected ~{expected_rows}. Using uniform spacing.")
            
            # Use detected table boundaries if available, otherwise – worst case – use defaults
            if len(detected_rows) >= 2:
                top_bound = detected_rows[0]
                bottom_bound = detected_rows[-1]
            else:
                top_bound = int(h * 0.05)
                bottom_bound = int(h * 0.95)
            
            # Create uniform row spacing for expected number of rows
            row_lines = np.linspace(top_bound, bottom_bound, expected_rows + 1).astype(int).tolist()
        
        # If detected rows are enough, use those – but ensure we have the right number
        else:
            row_lines = detected_rows
            
            # Check if the detected spacing between rows makes sense (i.e. evenly distributed, etc.)
            if not self._validate_row_spacing(row_lines, h):
                # If spacing is bad, abandon detection and use uniform spacing
                self.logger.warning("Row spacing validation failed, switching to uniform spacing")
                row_lines = self._fix_uniform_spacing(row_lines, expected_rows)

            # If spacing is good, do intelligent count adjustments:
            else:
                # If less than 26 rows were detected, interpolate missing ones
                if len(row_lines) < expected_rows + 1:
                    while len(row_lines) < expected_rows + 1:
                        # Find largest gap and split it:
                        gaps = [(row_lines[i+1] - row_lines[i], i) for i in range(len(row_lines)-1)]
                        largest_gap, gap_idx = max(gaps)

                        # Insert new row in the middle of largest gap:
                        new_row = (row_lines[gap_idx] + row_lines[gap_idx + 1]) // 2
                        row_lines.insert(gap_idx + 1, new_row)
                
                # If more than 26 rows were detected, remove the weakest ones (keep strongest signals):
                elif len(row_lines) > expected_rows + 1:
                    line_strengths = []
                    for line_pos in row_lines:
                        if 0 <= line_pos < len(h_proj):
                            line_strengths.append((h_proj[line_pos], line_pos))
                        else:
                            line_strengths.append((0, line_pos))
                    
                    line_strengths.sort(reverse=True)
                    keep_lines = {row_lines[0], row_lines[-1]}
                    
                    for _strength, pos in line_strengths:
                        if len(keep_lines) >= expected_rows + 1:
                            break
                        keep_lines.add(pos)
                    
                    row_lines = sorted(list(keep_lines))
        
        # 4. STANDARD MORPHOLOGICAL VERTICAL LINE DETECTION
        vker = self._get_line_kernel('vertical', 35)
        vlines = cv2.morphologyEx(binv, cv2.MORPH_OPEN, vker)
        v_proj = np.sum(vlines, axis=0)
        col_lines = self._find_lines_from_projection(v_proj, thresh_frac=0.25, min_gap=18)
        
        # Ensure image borders are included as grid boundaries
        if row_lines[0] > h * 0.05: row_lines = [0] + row_lines
        if row_lines[-1] < h * 0.95: row_lines = row_lines + [h - 1]
        if len(col_lines) >= 2:
            if col_lines[0] > w * 0.05: col_lines = [0] + col_lines
            if col_lines[-1] < w * 0.95: col_lines = col_lines + [w - 1]
        
        return {'row_lines': row_lines, 'col_lines': col_lines}


    #### ----- Grid Detection: Left Pages (Fixed Row Count) ----- ####

    def _detect_hybrid_grid_with_fixed_rows(self, left_crop: np.ndarray, expected_num_rows: int = 26) -> Dict:
        """
        Hybrid grid detection for left pages with enforced row count.

        Adapted grid detection accounting for challenges encountered with left pages, such as weaker
        lines. If necessary, apply to right pages as well. Approach:
        - Detects table boundaries from strong horizontal lines
        - Generates uniform row spacing based on detected boundaries
        - Uses standard column detection (morphological + projection) for columns

        Args:
            left_crop: Grayscale cropped image of the left table area
            expected_num_rows: Number of rows to enforce (default: 26, as in the AMNH ledger tables)

        Returns:
            Dictionary with 'row_lines' and 'col_lines' lists of detected line positions
        """
        h, w = left_crop.shape
        binv = self._standard_binarize(left_crop)
        
        # 1: CONSERVATIVE HORIZONTAL LINE DETECTION
        hker = self._get_line_kernel('horizontal', 30)
        hlines = cv2.morphologyEx(binv, cv2.MORPH_OPEN, hker)

        # Strengthen detected lines and close gaps
        hlines_closed = cv2.morphologyEx(hlines, cv2.MORPH_CLOSE, self._get_line_kernel('horizontal', 80))
        
        # Project to 1D and find line positions
        h_proj = np.sum(hlines_closed, axis=1)
        
        # 2: DETECT STRONGEST HORIZONTAL LINES FOR TABLE BOUNDARIES
        # Conservative threshold and large min_gap to only get strongest lines
        strong_rows = self._find_lines_from_projection(h_proj, thresh_frac=0.15, min_gap=30)
        
        # 3: DETERMINE TABLE BOUNDARIES
        # Attempt morphological approach first:
        if len(strong_rows) >= 2:
            first_row, last_row = strong_rows[0], strong_rows[-1]
        else:
            # Use default boundaries
            first_row, last_row = int(h * 0.05), int(h * 0.95)
        
        # 4: CREATE UNIFORM SPACING FOR EXPECTED NUMBER OF ROWS
        row_lines = np.linspace(first_row, last_row, expected_num_rows + 1).astype(int).tolist()
        
        # 5: STANDARD MORPHOLOGICAL VERTICAL LINE DETECTION
        vker = self._get_line_kernel('vertical', 60)
        vlines = cv2.morphologyEx(binv, cv2.MORPH_OPEN, vker)
        v_proj = np.sum(vlines, axis=0)
        col_lines = self._find_lines_from_projection(v_proj, thresh_frac=0.20, min_gap=16)
        
        # Ensure image borders are included as grid boundaries
        if not row_lines or row_lines[0] > h * 0.05: 
            row_lines = [0] + row_lines
        if not row_lines or row_lines[-1] < h * 0.95: 
            row_lines = row_lines + [h - 1]
        if col_lines and col_lines[0] > w * 0.05: 
            col_lines = [0] + col_lines
        if col_lines and col_lines[-1] < w * 0.95: 
            col_lines = col_lines + [w - 1]
        
        return {'row_lines': row_lines, 'col_lines': col_lines}

    
    #### ----- Grid Detection: Generating Cells ----- ####

    def _cells_from_lines(self, row_lines: List[int], col_lines: List[int], pad: int = 0) -> List[Tuple[int, int, int, int]]:
        """
        Generate cell bounding boxes from line positions.
        
        Takes the detected row and column line positions and creates rectangular 
        cell boundaries at each intersection. This is the core function that converts
        the detected grid lines into actual cell coordinates for OCR processing.
        
        Args:
            row_lines: Y-coordinates of horizontal table lines
            col_lines: X-coordinates of vertical table lines
            pad: Padding to add/subtract from cell boundaries (default: 0). Positive values shrink cells, negative values expand them
        
        Returns:
            List of cell bounding boxes as (x1, y1, x2, y2) tuples
        """
        # Clean and sort line positions to ensure valid grid
        row_lines = sorted(set(int(r) for r in row_lines))
        col_lines = sorted(set(int(c) for c in col_lines))
        cells = []
        
        # Need at least 2 lines in each direction to form cells
        if len(row_lines) < 2 or len(col_lines) < 2:
            return cells
        
        # Generate cells at each grid intersection, using adjacent row and column pairs
        for r1, r2 in zip(row_lines[:-1], row_lines[1:]):
            for c1, c2 in zip(col_lines[:-1], col_lines[1:]):
                # Apply padding
                cells.append((c1 + pad, r1 + pad, c2 - pad, r2 - pad))
        
        return cells

    # ========== TEXT-AWARE PROCESSING ==========
    
    def _expand_cells_for_text(self, cells: List[Tuple[int, int, int, int]], table_crop: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Expand cell boundaries to accommodate text that extends beyond detected grid lines.

        Analyzes each cell to see if any text pixels are close to or beyond the current cell edges to prevent text cutoff. 
        Expands the cell boundaries outward if necessary to fully include the text to avoid issues during OCR. 

        COULD USE MORE REFINING! 

        Args:
            cells: List of cell bounding boxes as (x1, y1, x2, y2) tuples
            table_crop: Grayscale image of the cropped table area

        Returns:
            List of expanded cell bounding boxes as (x1, y1, x2, y2) tuples
        """
        expanded_cells = []
        
        for x1, y1, x2, y2 in cells:
            # Extract cell region
            if x1 >= x2 or y1 >= y2:
                expanded_cells.append((x1, y1, x2, y2))
                continue
                
            cell_img = table_crop[y1:y2, x1:x2]
            if cell_img.size == 0:
                expanded_cells.append((x1, y1, x2, y2))
                continue
            
            # Binarize cell image to detect text
            binary = cv2.adaptiveThreshold(cell_img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                        cv2.THRESH_BINARY_INV, 11, 2)
            
            # Find connected components (text)
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
            
            if num_labels > 1: # Meaning text was found (as background is label 0)
                # Find bounding box of all text components (filtering out background)
                text_areas = stats[1:, cv2.CC_STAT_AREA]

                # Filter out very small noise components
                min_text_area = max(10, cell_img.size * 0.002)
                valid_components = text_areas > min_text_area
                
                if np.any(valid_components):
                    # Calculate bounding box of all valid text components
                    valid_stats = stats[1:][valid_components]
                    
                    text_left = np.min(valid_stats[:, cv2.CC_STAT_LEFT])
                    text_top = np.min(valid_stats[:, cv2.CC_STAT_TOP])
                    text_right = np.max(valid_stats[:, cv2.CC_STAT_LEFT] + valid_stats[:, cv2.CC_STAT_WIDTH])
                    text_bottom = np.max(valid_stats[:, cv2.CC_STAT_TOP] + valid_stats[:, cv2.CC_STAT_HEIGHT])
                    
                    # Check if text extends beyond current cell boundaries with margin (here 3 px of margin around text)
                    margin = 3

                    # Calculate necessary expansion
                    expand_left = max(0, margin - text_left) if text_left < margin else 0
                    expand_top = max(0, margin - text_top) if text_top < margin else 0
                    expand_right = max(0, text_right - (x2-x1) + margin) if text_right > (x2-x1-margin) else 0
                    expand_bottom = max(0, text_bottom - (y2-y1) + margin) if text_bottom > (y2-y1-margin) else 0
                    
                    # Apply expansion
                    new_x1 = max(0, x1 - expand_left)
                    new_y1 = max(0, y1 - expand_top)
                    new_x2 = min(table_crop.shape[1], x2 + expand_right)
                    new_y2 = min(table_crop.shape[0], y2 + expand_bottom)
                    
                    expanded_cells.append((new_x1, new_y1, new_x2, new_y2))
                else:
                    expanded_cells.append((x1, y1, x2, y2)) #No valid text found
            else:
                expanded_cells.append((x1, y1, x2, y2)) #No text found
        
        return expanded_cells

    def _assess_cell_quality(self, cells: List[Tuple[int, int, int, int]], 
                            table_crop: np.ndarray) -> float:
        """
        Assess quality of cell detection by checking for text cutoff at edges (0=poor, 1=excellent).

        Analyzes each cell to detect if test is being cut off at the boundaries,
        which indicates poor cell detection quality. Returns a score from 0 to 1, where 1 indicates
        perfect cell boundaries and 0 indicates severe cutoff issues.

        Args:
            cells: List of cell bounding boxes as (x1, y1, x2, y2) tuples
            table_crop: Grayscale image of the cropped table area

        Returns:
            Average quality score (0.0 = poor, 1.0 = excellent)
        """
        if not cells:
            return 0.0
        
        quality_scores = []
        
        for x1, y1, x2, y2 in cells:
            # Skip invalid cells
            if x1 >= x2 or y1 >= y2:
                quality_scores.append(0.0)
                continue
                
            cell_img = table_crop[y1:y2, x1:x2]
            if cell_img.size == 0:
                quality_scores.append(0.0)
                continue

            # Binarize to detect text    
            binary = cv2.adaptiveThreshold(cell_img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                        cv2.THRESH_BINARY_INV, 11, 2)
            
            h, w = binary.shape
            # Calculate edge thickness based on cell size
            edge_thickness = max(1, min(h, w) // 15)
            
            # Check density of text pixels at edges:
            if h > edge_thickness * 2 and w > edge_thickness * 2:
                top_edge = np.sum(binary[:edge_thickness, :]) / (edge_thickness * w * 255)
                bottom_edge = np.sum(binary[-edge_thickness:, :]) / (edge_thickness * w * 255)
                left_edge = np.sum(binary[:, :edge_thickness]) / (h * edge_thickness * 255)
                right_edge = np.sum(binary[:, -edge_thickness:]) / (h * edge_thickness * 255)
                
                # High edge density suggests that text is being cut off
                max_edge_density = max(top_edge, bottom_edge, left_edge, right_edge)
                
                # Score: lower edge density = better quality
                cell_quality = 1.0 - min(1.0, max_edge_density * 2.5)
            else:
                # Very small cells get medium quality, since they can't be assessed well/reliably
                cell_quality = 0.5
                
            quality_scores.append(cell_quality)
        
        return np.mean(quality_scores)


    def _apply_text_aware_processing(self, cells: List[Tuple[int, int, int, int]], 
                                    table_crop: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Apply text-aware processing with cell expansion if needed, based on quality assessment.

        Determines whether to use text-expanded cells or original cells based on quality assessment.
        Uses expansion if it improves quality or if the original quality was poor.

        Args:
            cells: List of cell bounding boxes as (x1, y1, x2, y2) tuples
            table_crop: Grayscale image of the cropped table area
        
        Returns:
            List of final cell bounding boxes as (x1, y1, x2, y2) tuples
        """
        if not cells:
            return cells
        
        # Assess quality of original cell boundaries
        initial_quality = self._assess_cell_quality(cells, table_crop)

        # Generate text-aware expanded cells
        expanded_cells = self._expand_cells_for_text(cells, table_crop)

        # Assess quality after expansion
        expanded_quality = self._assess_cell_quality(expanded_cells, table_crop)
        
        # Use expanded cells if they're better quality, or if initial quality was poor
        if expanded_quality > initial_quality or initial_quality < 0.6:
            return expanded_cells
        else:
            return cells


    #### ----- Main Processing Pipeline: Single Page ----- ####
    
    def process_single_page(self,
                            image_path: Union[str, Path],
                            output_dir: Optional[Union[str, Path]] = None,
                            save_cell_images: bool = False,
                            save_debug_overlays: bool = False
                            ) -> TableDetectionResult:
        """
        Process a single ledger page through the complete table detection pipeline.

        This is the main orchestration function that coordinates all processing steps from
        raw image input to final cell extraction and handles the full workflow: page splitting,
        skew correction, table boundary detection, grid detection, and cell extraction with
        text-aware adjustments.

        Args:
            image_path: Path to the input image file
            output_dir: Optional directory to save outputs (required if saving enabled)
            save_cell_images: Whether to save individual cell images (default: False)
            save_debug_overlays: Whether to save debug overlay images (default: False)

        Returns:
            TableDetectionResult object containing all relevant detection information:
            - Processing success/failure status
            - Detected cell coordinates for both left and right pages
            - Processing metadata (skew angles, grid sizes, processing time, etc.)
            - Error information if processing failed

        Pipeline Overview:
            1. Input validation and image loading
            2. Page splitting into left and right halves
            3. Individual side processing:
                a. Skew estimation and correction
                b. Table boundary detection (with fallback)
                c. Grid detection with fixed row count enforcement (default 26 rows)
                d. Cell generation and text-aware expansion
            4. Result compilation and return
        """
        import time
        start_time = time.time()
        
        try:
            # 1: INPUT VALIDATION & IMAGE LOADING
            image_path = Path(image_path)
            if not image_path.exists():
                return TableDetectionResult(
                    filename=image_path.name,
                    success=False,
                    error_message=f"File not found: {image_path}"
                )
            
            # Load in grayscale
            gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                return TableDetectionResult(
                    filename=image_path.name,
                    success=False,
                    error_message="Could not load image"
                )
            
            # 2: PAGE SPLITTING
            left_raw, right_raw, split_x = self._auto_split_pages(gray)
            
            # 3: PROCESS EACH SIDE INDIVIDUALLY
            results = {}
            for side, patch in [("left", left_raw), ("right", right_raw)]:
                # Skew correction
                angle = self._estimate_skew_angle(patch)
                rotated = self._rotate_image_keep_size(patch, -angle)
                
                # Table bounds detection
                lx, ly, rx, ry = self._detect_table_bounds_projection(rotated)
                ph, pw = rotated.shape

                # Calculate fallback condition, if needed
                area_ratio = (rx - lx) * (ry - ly) / (pw * ph + 1e-6)
                use_fallback_now = self.use_contour_fallback and area_ratio < 0.35
                
                if use_fallback_now:
                    used_fallback = True
                    lx, ly, rx, ry = self._detect_table_bounds_contour(rotated)
                else:
                    used_fallback = False
                
                # Store results for the respective side
                results[side] = {
                    'skew_angle': angle,
                    'bounds': (lx, ly, rx, ry),
                    'rotated_gray': rotated,
                    'used_fallback': used_fallback
                }
            
            # 4: TABLE GRID DETECTION & CELL EXTRACTION
            # Fixed expected number of rows for both sides
            EXPECTED_ROWS = 26
            
            # 4a - Right Side:
            R = results['right']
            rx1, ry1, rx2, ry2 = R['bounds']
            right_crop = R['rotated_gray'][ry1:ry2, rx1:rx2]
            right_grid = self._detect_table_grid_with_fixed_rows(right_crop, EXPECTED_ROWS)
            right_cells_initial = self._cells_from_lines(right_grid['row_lines'], right_grid['col_lines'], pad=0)
            
            # Apply text-aware processing to right cells (checking if any are cutting off text)
            right_cells = self._apply_text_aware_processing(right_cells_initial, right_crop)
            
            # 4b - Left Side:
            L = results['left']
            lx1, ly1, lx2, ly2 = L['bounds']
            left_crop = L['rotated_gray'][ly1:ly2, lx1:lx2]
            left_grid = self._detect_hybrid_grid_with_fixed_rows(left_crop, EXPECTED_ROWS)
            left_cells_initial = self._cells_from_lines(left_grid['row_lines'], left_grid['col_lines'], pad=0)
            
            # Apply text-aware processing to left cells (checking if any are cutting off text)
            left_cells = self._apply_text_aware_processing(left_cells_initial, left_crop)

            # 5: COMPILE FINAL RESULTS
            processing_time = time.time() - start_time
            
            result = TableDetectionResult(
                filename=image_path.name,
                success=True,
                split_x=split_x,
                left_skew=L['skew_angle'],
                right_skew=R['skew_angle'],
                left_grid_size=(max(len(left_grid['row_lines'])-1, 0), max(len(left_grid['col_lines'])-1, 0)),
                right_grid_size=(max(len(right_grid['row_lines'])-1, 0), max(len(right_grid['col_lines'])-1, 0)),
                left_cells=left_cells,
                right_cells=right_cells,
                left_used_fallback=L['used_fallback'],
                right_used_fallback=R['used_fallback'],
                processing_time=processing_time
            )
            
            # 6: OPTIONAL SAVING
            if (save_cell_images or save_debug_overlays) and output_dir:
                output_dir = Path(output_dir)
                output_dir.mkdir(parents=True, exist_ok=True)
                
                if save_cell_images:
                    self._save_cell_images(image_path, result, output_dir)
                
                if save_debug_overlays:
                    self._save_debug_overlays(image_path, result, output_dir)
            
            return result
        
        # 7: ERROR HANDLING
        except Exception as e:
            processing_time = time.time() - start_time
            self.logger.error(f"Error processing {image_path.name}: {str(e)}")
            return TableDetectionResult(
                filename=image_path.name,
                success=False,
                error_message=str(e),
                processing_time=processing_time
            )

    
    #### ----- Main Processing Pipeline: Batch Processing / Multiple Pages ----- ####

    def process_batch(self, 
                      input_dir: Union[str, Path],
                      output_dir: Optional[Union[str, Path]] = None,
                      max_workers: int = 4,
                      file_patterns: List[str] = ["*.jpg", "*.jpeg", "*.png", "*.tiff"],
                      save_results: bool = True,
                      save_cell_images: bool = False,
                      save_debug_overlays: bool = True) -> List[TableDetectionResult]:
        """
        Batch-process many ledger pages at the same time, with configurable output options.

        Args:
            input_dir: Directory containing input image files
            output_dir: Directory to save output results (created if it doesn't exist)
                    If None, no files are saved
            max_workers: Number of parallel workers for processing (default: 4). Currently unused, processing is sequential for stability.
            file_patterns: List of glob patterns to match image files (default: common image formats)
            save_results: Whether to save batch results metadata as JSON (default: True)
            save_cell_images: Whether to save individual cell images for OCR (default: True)
            save_debug_overlays: Whether to save debug overlay images (default: True)

        Returns:
            List of TableDetectionResult objects for each processed image
        
        Outputs (when output_dir provided):
            - batch_results.json: Processing metadata and statistics for all files
            - debug_overlays/: Grid visualization images for visual validation
            - cells/: Individual cell images organized by page (if save_cell_images=True)
        """
        # 1: SETUP INPUT/OUTPUT DIRECTORIES
        input_dir = Path(input_dir)
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
        
        # 2: FIND IMAGE FILES
        image_files = []
        for pattern in file_patterns:
            image_files.extend(list(input_dir.glob(pattern)))
            image_files.extend(list(input_dir.rglob(pattern)))
        
        image_files = list(set(image_files))
        print(f"Found {len(image_files)} images to process")
        
        if not image_files:
            print(f"No images found in {input_dir}")
            return []
        
        # 3: PROCESS IMAGE FILES SEQUENTIALLY
        # Parallel processing might be needed for larger batches
        results = []
        for i, img_path in enumerate(image_files, 1):
            # Display progress
            print(f"[{i}/{len(image_files)}] Processing {img_path.name}...")

            # Process single page and collect result
            result = self.process_single_page(
                img_path,
                output_dir=output_dir if (save_cell_images or save_debug_overlays) else None,
                save_cell_images=save_cell_images,
                save_debug_overlays=save_debug_overlays
            )
            results.append(result)
            
            # Print immediate result status
            status = "✓" if result.success else "✗"
            print(f"  {status} {result.filename}")
        
        # Save batch results
        if save_results and output_dir:
            self._save_batch_results(results, output_dir)
        
        # Print summary
        self._print_batch_summary(results)
        
        return results


    #### ----- Output Functions: Save Visual Debug Images ----- ####
    
    def _save_debug_overlays(self, image_path: Path,  result: TableDetectionResult, output_dir: Path):
        """
        Save debug overlay images showing detected grids on the full page sides.

        Creates images for visual validation by drawing the detected table boundaries and individual cell
        rectangles over the original page scan images. Saves these images to a specified output directory.

        Args:
            image_path: Path to the original input image file
            result: TableDetectionResult object containing detected grid information
            output_dir: Output directory where debug images will be saved

        Outputs:
            - Creates 'debug_overlays' subdirectory in output_dir
            - Saves two PNG files: one for the left page, one for the right
            - Files named: "{original_filename}_left_grid_overlay.png" and
                          "{original_filename}_right_grid_overlay.png"
        """
        # Skip processing if table detection failed
        if not result.success:
            return
        
        # Create subdirectory for debug overlays
        debug_dir = output_dir / "debug_overlays"
        debug_dir.mkdir(parents=True, exist_ok=True)
        
        # Load original image
        gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            return
        
        # Split image into left and right pages, as done in the main processing pipeline
        left_raw, right_raw, _ = self._auto_split_pages(gray)
        
        # Process each side for visualization
        for side, patch, cells in [("left", left_raw, result.left_cells), 
                                ("right", right_raw, result.right_cells)]:
            if cells is None:
                continue
            
            # Apply skew correction to get the rotated image
            angle = result.left_skew if side == "left" else result.right_skew
            rotated = self._rotate_image_keep_size(patch, -angle)

            # Convert to color for overlay visualization
            overlay_img = cv2.cvtColor(rotated, cv2.COLOR_GRAY2BGR)
            
            # Get table bounds to understand offset
            lx, ly, rx, ry = self._detect_table_bounds_projection(rotated)
            ph, pw = rotated.shape
            area_ratio = (rx - lx) * (ry - ly) / (pw * ph + 1e-6)
            
            if self.use_contour_fallback and area_ratio < 0.35:
                lx, ly, rx, ry = self._detect_table_bounds_contour(rotated)
            
            # Draw table bounds rectangle (yellow)
            cv2.rectangle(overlay_img, (lx, ly), (rx, ry), (0, 255, 255), 2)
            
            # Draw individual cell boundaries
            for i, (x1, y1, x2, y2) in enumerate(cells):
                # Convert cell coordinates from being relative to the table crop to full image by adding offsets
                cell_x1 = lx + x1
                cell_y1 = ly + y1
                cell_x2 = lx + x2
                cell_y2 = ly + y2
                
                # Draw cell rectangles (green)
                cv2.rectangle(overlay_img, (cell_x1, cell_y1), (cell_x2, cell_y2), (0, 255, 0), 1)
                
                # Add cell number as text
                cv2.putText(overlay_img, str(i), (cell_x1 + 5, cell_y1 + 15), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
            
            # Add info text with background
            info_text = f"{side.upper()}: {len(cells)} cells, skew: {angle:.1f}°"
            text_size = cv2.getTextSize(info_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
            cv2.rectangle(overlay_img, (5, 5), (text_size[0] + 15, 40), (0, 0, 0), -1)
            cv2.putText(overlay_img, info_text, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            
            # Save debug overlay
            debug_filename = f"{result.filename.replace('.', '_')}_{side}_grid_overlay.png"
            debug_path = debug_dir / debug_filename
            cv2.imwrite(str(debug_path), overlay_img)
    
    
    #### ----- Output Functions: Saving Results and Cell Images ----- ####

    def _save_cell_images(self, image_path: Path, result: TableDetectionResult, output_dir: Path):
        """
        Extract and save individual cell images for OCR processing.
        
        Takes the detected cell boundaries and extracts each cell as a separate image file, organized
        by page and side. This can create the input dataset for subsequent OCR processing.

        Args:
            image_path: Path to the original input image file
            result: TableDetectionResult object containing detected cell information
            output_dir: Output directory where cell images will be saved

        Outputs:
            Creates organized directory structure:
            output_dir/
            └── cells/
                └── {filename_without_extension}/
                    ├── left_cell_000.png
                    ├── left_cell_001.png
                    ├── ...
                    ├── right_cell_000.png
                    ├── right_cell_001.png
                    └── ...
        
        Cell Image Naming Convention:
            - Format: "{side}_cell_{index:03d}.png"
            - side: "left" or "right" 
            - index: Zero-padded 3-digit cell number (000, 001, 002, ...)
            - Example: "left_cell_025.png", "right_cell_142.png"
        """
        if not result.success:
            return
        
        # Create subdirectory for each respective page
        page_dir = output_dir / "cells" / result.filename.replace('.', '_')
        page_dir.mkdir(parents=True, exist_ok=True)
        
        # Load original image in grayscale
        gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            return
        
        # Process and save cells for both sides
        left_raw, right_raw, _ = self._auto_split_pages(gray)
        
        for side, patch, cells in [("left", left_raw, result.left_cells), 
                                ("right", right_raw, result.right_cells)]:
            if cells is None:
                continue

            # Apply skew correction    
            angle = result.left_skew if side == "left" else result.right_skew
            rotated = self._rotate_image_keep_size(patch, -angle)
            
            # Apply table bounds detection
            lx, ly, rx, ry = self._detect_table_bounds_projection(rotated)
            ph, pw = rotated.shape
            area_ratio = (rx - lx) * (ry - ly) / (pw * ph + 1e-6)
            
            if self.use_contour_fallback and area_ratio < 0.35:
                lx, ly, rx, ry = self._detect_table_bounds_contour(rotated)
            
            # Crop to table bounds
            table_crop = rotated[ly:ry, lx:rx]
            
            # Save each cell
            for i, (x1, y1, x2, y2) in enumerate(cells):
                cell_img = table_crop[y1:y2, x1:x2]
                if cell_img.size > 0:
                    cell_path = page_dir / f"{side}_cell_{i:03d}.png"
                    cv2.imwrite(str(cell_path), cell_img)


    def _save_batch_results(self, results: List[TableDetectionResult], output_dir: Path):
        """
        Save overview of batch processing result metadata as JSON.
        
        Args:
            results: List of TableDetectionResult objects from batch processing
            output_dir: Output directory where results JSON will be saved

        Outputs:
            Creates 'batch_results.json' containing:
            - Per-file processing results and metadata
            - Success/failure status for each image
            - Detected grid sizes and skew angles
            - Processing times
        """
        results_data = []
        
        for result in results:
            data = {
                'filename': result.filename,
                'success': result.success,
                'error_message': result.error_message,
                'processing_time': result.processing_time,
            }
            
            if result.success:
                data.update({
                    'split_x': result.split_x,
                    'left_skew': result.left_skew,
                    'right_skew': result.right_skew,
                    'left_grid_size': result.left_grid_size,
                    'right_grid_size': result.right_grid_size,
                    'left_cells_count': len(result.left_cells) if result.left_cells else 0,
                    'right_cells_count': len(result.right_cells) if result.right_cells else 0,
                    'left_used_fallback': result.left_used_fallback,
                    'right_used_fallback': result.right_used_fallback,
                })
            
            results_data.append(data)
        
        results_file = output_dir / "batch_results.json"
        with open(results_file, 'w') as f:
            json.dump(results_data, f, indent=2, separators=(',', ': '))
        
        print(f"Saved batch results to {results_file}")


    def _print_batch_summary(self, results: List[TableDetectionResult]):
        """
        Print a summary of batch processing results in the console.
        
        Provides immediate feedback on batch processing performance, including success rates,
        timing statistics, and errors.

        Args:
            results: List of TableDetectionResult objects from batch processing
        """
        total = len(results)
        successful = sum(1 for r in results if r.success)
        failed = total - successful
        
        if total == 0:
            print("\n" + "="*60)
            print("BATCH PROCESSING SUMMARY")
            print("="*60)
            print("No files were processed.")
            print("="*60)
            return
        
        if successful > 0:
            valid_times = [r.processing_time for r in results 
                          if r.success and r.processing_time is not None]
            
            if valid_times:
                avg_time = np.mean(valid_times)
                total_time = sum(valid_times)
                min_time = min(valid_times)
                max_time = max(valid_times)
            else:
                avg_time = total_time = min_time = max_time = 0
        else:
            avg_time = total_time = min_time = max_time = 0
        
        print("\n" + "="*60)
        print("BATCH PROCESSING SUMMARY")
        print("="*60)
        print(f"Total files processed: {total}")
        print(f"Successful: {successful} ({successful/total*100:.1f}%)")
        print(f"Failed: {failed} ({failed/total*100:.1f}%)")
        
        if successful > 0 and avg_time > 0:
            print(f"Average processing time: {avg_time:.2f}s")
            print(f"Total processing time: {total_time:.1f}s")
            
            if total > 1:
                print(f"Fastest file: {min_time:.2f}s")
                print(f"Slowest file: {max_time:.2f}s")
        
        if failed > 0:
            print("\nFailed files:")
            for result in results:
                if not result.success:
                    error_msg = result.error_message or "Unknown error"
                    print(f"  - {result.filename}: {error_msg}")
        
        if failed > 0:
            failure_rate = (failed / total) * 100
            
            if failure_rate > 20:
                print(f"\nHigh failure rate ({failure_rate:.1f}%). Consider:")
                print("   - Checking input image quality")
                print("   - Adjusting detection parameters")
                print("   - Reviewing failed files manually")
            elif failure_rate > 5:
                print(f"\nModerate failure rate ({failure_rate:.1f}%). Review failed files.")
        else:
            print(f"\nAll {total} files processed successfully.")
        
        if successful > 1 and avg_time > 0:
            files_per_minute = 60 / avg_time if avg_time > 0 else 0
            print(f"\nPerformance: ~{files_per_minute:.1f} files per minute")
        
        print("="*60)


#### ----- EXAMPLE USAGE ----- ####

def main():
    """Example usage of the table detection pipeline."""
    
    # Initialize detector with custom parameters if needed
    detector = LedgerTableDetector(
        center_window_ratio=0.25,
        use_contour_fallback=True,
        h_thresh_frac=0.10,
        max_skew_deg=15
    )
    
    # Process a single page
    result = detector.process_single_page("sample_page.jpg")
    if result.success:
        print(f"Successfully processed {result.filename}")
        print(f"Left cells: {len(result.left_cells)}, Right cells: {len(result.right_cells)}")
    
    # Process a batch of pages
    results = detector.process_batch(
        input_dir="input_directory/",
        output_dir="output_directory/",
        save_results=True,          # Set to True if metadata should be saved as JSON
        save_cell_images=True,      # Set to True if individual cell images should be saved for OCR
        save_debug_overlays=True    # Set to True if overlay images showing the whole page grids should be saved for debugging
    )
    
    # Access results programmatically
    for result in results:
        if result.success:
            print(f"{result.filename}: "
                  f"L:{result.left_grid_size}, R:{result.right_grid_size}, "
                  f"Time: {result.processing_time:.2f}s")


if __name__ == "__main__":
    main()