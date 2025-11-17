# AMNH Ledger Table Detection - API Documentation

**Date:** November 2025  
**Author:** Ole Siever (olesiever@icloud.com)


## Table of Contents

1. [Overview](#overview)
2. [Quick Start](#quick-start)
3. [Core Classes](#core-classes)
4. [Main Methods](#main-methods)
5. [Configuration Parameters](#configuration-parameters)
6. [Output Formats](#output-formats)
7. [Usage Examples](#usage-examples)
8. [Error Handling](#error-handling)
9. [Performance Guidelines](#performance-guidelines)
10. [Troubleshooting](#troubleshooting)

## Overview

The AMNH Ledger Table Detection API provides automated extraction of table grids and individual cells from ledger page scans. The pipeline is specifically designed for the AMNH Invertebrates collection ledger books with their consistent 26-row table structure.

### Key Features

- **Automatic page splitting** from double-page scans
- **Skew detection and correction** using Hough line detection
- **Table boundary detection** with fallback method in case of faint lines
- **Fixed-structure grid detection** enforcing 26 rows per page, ensuring correct detection
- **Text-aware cell expansion** to prevent potential content cutoff
- **Batch processing** with configurable output options

### System Requirements

- Python 3.7+
- OpenCV 4.5.0+
- NumPy 1.21.0+
- Standard library modules: `pathlib`, `typing`, `dataclasses`, `json`, `logging`


## Quick Start

```python
from table_detection import LedgerTableDetector
from pathlib import Path

# Initialize detector
detector = LedgerTableDetector()

# Process single page and just return metrics
result = detector.process_single_page("ledger_page.jpg")

# OR: Process single page and save cell images and debug overlays
result = detector.process_single_page(
    "ledger_page.jpg",
    output_dir=Path("output_results/"),
    save_cell_images=True,
    save_debug_overlays=True)

# OR: Process batch of images
results = detector.process_batch(
    input_dir=Path("input_images/"),
    output_dir=Path("output_results/"),
    save_cell_images=True,
    save_debug_overlays=True
)
```


## Core Classes

### `LedgerTableDetector`

Main detection class that orchestrates the complete processing pipeline.

```python
class LedgerTableDetector:
    def __init__(self, 
                 center_window_ratio: float = 0.10,
                 use_contour_fallback: bool = True,
                 h_thresh_frac: float = 0.10,
                 max_skew_deg: float = 15)
```

**Purpose:** Provides the complete table detection pipeline.

**Key Capabilities:**
- Page preprocessing (splitting, skew correction)
- Table boundary detection with fallback methods
- Grid detection with fixed row count enforcement
- Cell extraction with text-aware processing
- Batch processing with configurable outputs

### `TableDetectionResult`

Data container for processing results from a single page.

```python
@dataclass
class TableDetectionResult:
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
```

**Purpose:** Encapsulates all detection results and metadata for a single ledger page.

**Key Attributes:**
- **Processing status:** `success`, `error_message`, `processing_time`
- **Page geometry:** `split_x`, `left_skew`, `right_skew`
- **Grid information:** `left_grid_size`, `right_grid_size`
- **Cell coordinates:** `left_cells`, `right_cells` as `(x1, y1, x2, y2)` tuples
- **Quality metadata:** `left_used_fallback`, `right_used_fallback`


## Main Methods

### `process_single_page(image_path, output_dir, **options)`

Process a single ledger page through the complete detection pipeline. Optionally with saving output images, etc.

**Parameters:**
- `image_path` (str | Path): Path to input image file
- `output_dir` (str | Path, optional): Directory to save outputs. Created if doesn't exist. Required if saving enabled. Default: None
- `save_cell_images` (bool): Whether to save individual cell images for OCR processing. Default: False
- `save_debug_overlays` (bool): Whether to save debug visualization images. Default: False

**Returns:**
- `TableDetectionResult`: Complete processing results

**Example:**
```python
# Just get results as output in console (lightweight)
result = detector.process_single_page("ledger_page.jpg")

# OR: Get cell images, debug overlays, etc.
result = detector.process_single_page(
    "ledger_page.jpg",
    output_dir="output/",
    save_cell_images=True,
    save_debug_overlays=True
)

# OR: Just get debug overlays for quick inspection
result = detector.process_single_page(
    "ledger_page.jpg",
    output_dir="output/",
    save_debug_overlays=True
)

if result.success:
    print(f"Successfully processed {result.filename}")
    print(f"Left page: {len(result.left_cells)} cells")
    print(f"Right page: {len(result.right_cells)} cells")
    print(f"Processing time: {result.processing_time:.2f}s")
else:
    print(f"Failed to process {result.filename}: {result.error_message}")
```

### `process_batch(input_dir, output_dir, **options)`

Batch process multiple ledger pages with configurable output options.

**Parameters:**
- `input_dir` (str | Path): Directory containing input images
- `output_dir` (str | Path, optional): Output directory for results
- `max_workers` (int): Number of parallel workers (currently unused, default: 4)
- `file_patterns` (List[str]): File patterns to match (default: `["*.jpg", "*.jpeg", "*.png", "*.tiff"]`)
- `save_results` (bool): Save batch metadata as JSON (default: True)
- `save_cell_images` (bool): Extract individual cell images (default: False)
- `save_debug_overlays` (bool): Save grid visualization images (default: True)

**Returns:**
- `List[TableDetectionResult]`: Results for all processed images

**Example:**
```python
results = detector.process_batch(
    input_dir="ledger_scans/",
    output_dir="processing_results/",
    save_cell_images=True,
    save_debug_overlays=True,
    file_patterns=["*.jpg", "*.png"]
)

success_rate = sum(r.success for r in results) / len(results) * 100
print(f"Success rate: {success_rate:.1f}%")
```


## Configuration Parameters

### Core Detection Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `center_window_ratio` | float | 0.10 | Fraction of image width to search for page split |
| `use_contour_fallback` | bool | True | Enable contour-based detection as fallback |
| `h_thresh_frac` | float | 0.10 | Minimum threshold for horizontal line detection |
| `max_skew_deg` | float | 15 | Maximum expected page rotation (prevents over-correction) |

### Parameter Tuning Guidelines

**`center_window_ratio`** (0.05 - 0.20):
- **Lower values (0.05):** More precise page splitting, good for well-centered scans
- **Higher values (0.20):** More tolerant of off-center binding, good for varied scan quality

**`h_thresh_frac`** (0.05 - 0.25):
- **Lower values (0.05):** More sensitive line detection, captures faint table lines
- **Higher values (0.15):** More conservative detection, reduces false positives

**`max_skew_deg`** (5 - 30):
- **Lower values (5):** Prevents over-correction on well-aligned scans
- **Higher values (20):** Allows correction of severely skewed pages

### Example Configurations

```python
# Conservative settings (high-quality scans)
detector_conservative = LedgerTableDetector(
    center_window_ratio=0.05,
    h_thresh_frac=0.15,
    max_skew_deg=10
)

# Aggressive settings (poor-quality scans)
detector_aggressive = LedgerTableDetector(
    center_window_ratio=0.15,
    h_thresh_frac=0.05,
    max_skew_deg=20
)
```


## Output Formats

### File Structure

When using `process_batch()` with output directory:

```
output_directory/
├── batch_results.json          # Processing metadata
├── debug_overlays/             # Grid visualization images
│   ├── page001_jpg_left_grid_overlay.png
│   ├── page001_jpg_right_grid_overlay.png
│   └── ...
└── cells/                      # Individual cell images (if enabled)
    ├── page001_jpg/
    │   ├── left_cell_000.png
    │   ├── left_cell_001.png
    │   ├── right_cell_000.png
    │   └── ...
    └── page002_jpg/
        └── ...
```

### JSON Metadata Format

`batch_results.json` contains:

```json
[
  {
    "filename": "page001.jpg",
    "success": true,
    "processing_time": 2.34,
    "split_x": 1650,
    "left_skew": -1.2,
    "right_skew": 0.8,
    "left_grid_size": [26, 4],
    "right_grid_size": [26, 6],
    "left_cells_count": 104,
    "right_cells_count": 156,
    "left_used_fallback": false,
    "right_used_fallback": false
  }
]
```

### Cell Coordinate Format

Cell positions are returned as `(x1, y1, x2, y2)` tuples:
- `(x1, y1)`: Top-left corner
- `(x2, y2)`: Bottom-right corner
- Coordinates relative to the cropped table area
- All values in pixels


## Troubleshooting

### Common Issues

**1. Poor Cell Detection Quality**

*Symptoms:* Many cells missing text, irregular cell sizes

*Solutions:*
- Reduce `h_thresh_frac` to detect fainter lines
- Check if `use_contour_fallback=True` is enabled
- Examine debug overlay images for detection issues

```python
# More sensitive detection
detector = LedgerTableDetector(h_thresh_frac=0.05)
```

**2. Incorrect Page Splitting**

*Symptoms:* Text from one page appears in the other page's cells

*Solutions:*
- Increase `center_window_ratio` for off-center binding
- Check input image quality and centering

```python
# More tolerant page splitting
detector = LedgerTableDetector(center_window_ratio=0.20)
```

**3. Over/Under Skew Correction**

*Symptoms:* Pages appear tilted after processing

*Solutions:*
- Adjust `max_skew_deg` parameter
- Check if input images have unusual rotation

```python
# Conservative skew correction
detector = LedgerTableDetector(max_skew_deg=5)
```

**4. High Fallback Usage**

*Symptoms:* Many pages use contour-based detection

*Solutions:*
- Lower `h_thresh_frac` for more sensitive line detection
- Check image preprocessing and quality
- Consider custom parameter tuning for your dataset

### Debug Workflow

1. **Enable debug overlays** to visualize detection:
   ```python
   results = detector.process_batch(save_debug_overlays=True)
   ```

2. **Check processing metadata**:
   ```python
   for result in results:
       if result.left_used_fallback or result.right_used_fallback:
           print(f"Fallback used for {result.filename}")
   ```

3. **Examine failed cases**:
   ```python
   failed_files = [r.filename for r in results if not r.success]
   print(f"Failed files: {failed_files}")
   ```

4. **Parameter sweep testing**:
   ```python
   # Test different parameter combinations
   test_params = [
       {'h_thresh_frac': 0.05, 'max_skew_deg': 10},
       {'h_thresh_frac': 0.10, 'max_skew_deg': 15},
       {'h_thresh_frac': 0.15, 'max_skew_deg': 20}
   ]
   
   for params in test_params:
       detector = LedgerTableDetector(**params)
       result = detector.process_single_page("test_image.jpg")
       print(f"Params {params}: Success={result.success}")
   ```

### Support and Contact

For technical issues or questions about the AMNH Ledger Table Detection API:

- **Documentation:** This file and inline docstrings in `table_detection.py`
- **Sample Code:** See `table-delineation.ipynb` for development examples
- **Debug Tools:** Use `save_debug_overlays=True` for visual validation

---

*Last updated: November 2025*  
*API Version: 2.0*