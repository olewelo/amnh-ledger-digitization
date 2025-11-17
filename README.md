# AMNH Ledger Digitization — Table Detection

> Beta Version. The text-aware cell expansion might still need tweaks.

[![Python 3.7+](https://img.shields.io/badge/python-3.7+-blue.svg)](https://www.python.org/downloads/)
[![OpenCV](https://img.shields.io/badge/opencv-4.5+-green.svg)](https://opencv.org/)

Automated detection of table grids and extraction of individual cells from the AMNH Invertebrates ledger books. This is essentially the first step in digitizing the content of the pages. In a next step, handwriting-OCR can be employed to convert each cell's content into machine-readable text.

Essentially, this pipeline consists of the following steps:
1. Splitting double-page scans of ledger pages into left/right pages, which simplifies line recognition
2. Correcting for page skew (rotation)
3. Detecting outer table boundaries
4. Detecting horizontal and vertical lines within table boundaries and intelligently converting them into a 26-line grid
5. Extracting individual cell images

By first defining cell boundaries correctly through the table detection pipeline, subsequent OCR can work much more accurately.

## Quick Start

The quickest start is by cloning this repo to your local machine and running the following commands:

### Installation
```bash
pip install -r requirements.txt
```

### Basic Usage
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

# Process batch of images
results = detector.process_batch(
    input_dir=Path("input_images/"),
    output_dir=Path("output/"),
    save_cell_images=True,
    save_debug_overlays=True
)
```

## System Architecture

The detection pipeline consists of five main stages:

**1. Page Preprocessing**
- Page Splitting: Automatically separates left and right pages from double-page scans
- Skew Detection: Uses Hough line detection to identify page rotation
- Skew Correction: Applies rotation to straighten table lines as best as possible

**2. Table Boundary Detection**
- Primary Method: Morphological approach to detect strongest horizontal/vertical lines
- Fallback Method: Contour-based detection for degraded images
- Validation: Ensures detected boundaries are of a reasonable size

**3. Grid Detection**
- Row Detection: Finds horizontal table lines visually, interpolate if necessary
- Column Detection: Identifies vertical line separators
- Fixed Structure: Enforces exactly 26 rows per page, which reduces false positives and negatives

**4. Cell Extraction**
- Boundary Generation: Creates rectangular cells from grid intersections
- Text-Aware Expansion: Enlarges cells if text appears cut off, works somewhat well — could use some fine-tuning!

**5. Output Generation**
- Saving Cell Images: Individual cell images ready for OCR
- Saving Debug Overlays: Image of each side of the respective ledger page, with detected grids overlaid for visual validation
- Saving Metadata: Processing statistics and quality metrics


## Output Structure

```
output_directory/
├── batch_results.json          # Processing metadata and statistics
├── debug_overlays/             # Visual validation images, full pages with detected grid overlaid
│   ├── page_001_jpg_left_grid_overlay.png
│   ├── page_001_jpg_right_grid_overlay.png
│   └── ...
└── cells/                      # Individual cell images for OCR
    ├── page_001_jpg/
    │   ├── left_cell_000.png
    │   ├── left_cell_001.png
    │   ├── right_cell_000.png
    │   └── ...
    └── page_002_jpg/
        └── ...
```

## Configuration

### Basic Parameters
```python
detector = LedgerTableDetector(
    center_window_ratio=0.10,    # Fraction of image width to search for page split (default: 0.10)
    use_contour_fallback=True,   # Whether to use contour-based detection as fallback (default: True)
    h_thresh_frac=0.10,          # Minimum threshold for horizontal line detection (default: 0.10)
    max_skew_deg=15              # Maximum expected page rotation/skew in degrees (default: 15)
)
```

### Parameter Tuning Guide

| Parameter | Default | Adjust When | Recommendation |
|-----------|---------|-------------|----------------|
| `h_thresh_frac` | 0.10 | Lines are faint/missing | Lower to 0.05-0.08 |
| `max_skew_deg` | 15 | Pages heavily rotated | Increase to 20-25 |
| `use_contour_fallback` | True | Poor image quality | Keep enabled |
| `center_window_ratio` | 0.10 | Pages misaligned | Increase to 0.15-0.20 |


## Troubleshooting

### Common Issues

**Problem**: No table boundaries detected
- **Cause**: Most likely very faint table lines
- **Solution**: Lower `h_thresh_frac` to 0.05

**Problem**: Text appears cut off in cells
- **Cause**: Grid detection inaccuracy
- **Solution**: Look into the `_expand_cells_for_text`, `_assess_cell_quality` and `_apply_text_aware_processing` functions. They might need some more finetuning.

**Problem**: Pages are heavily skewed after correction
- **Cause**: Most likely the binding curvature affecting line detection
- **Solution**: Increase `max_skew_deg` parameter

### Debug Tools

1. **Visual Validation**: Check `debug_overlays/` for grid accuracy
2. **Processing Logs**: Monitor console output for warnings
3. **Batch Results**: Review `batch_results.json` for patterns
4. **Cell Images**: Inspect individual cells for quality

## Documentation

- **[API Documentation](API_Documentation.md)**: Complete function reference
- **[Sample Run](sample_trial.ipynb)**: Simple code for test run on sample images
- **[Jupyter Notebook](table-delineation.ipynb)**: Development version, lets you easily iterate and experiment


## Testing

Run the pipeline on [sample data](sample_results/):

```python
# Test with provided samples
from table_detection import LedgerTableDetector

detector = LedgerTableDetector()
results = detector.process_batch(
    input_dir="sample_results/input/",
    output_dir="test_output/",
    save_cell_images=True,
    save_debug_overlays=True
)
```


---

**Developed for the [Goodheart Lab](https://www.goodheartlab.com) at the [American Museum of Natural History](https://www.amnh.org).**