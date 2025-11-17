# Sample Results - AMNH Table Detection

This directory contains example inputs and outputs to demonstrate the table detection pipeline capabilities.

## Directory Structure

```
sample_results/
├── input/                  # Sample ledger page images
│   ├── p0003_79876.jpg     # Example double-page ledger scan
│   └── p0006_79951.jpg     # Another example page
├── output/                 # Processing results
│   ├── batch_results.json  # Processing metadata
│   ├── debug_overlays/     # Visual validation images
│   │   ├── p0003_79876_jpg_left_grid_overlay.png
│   │   ├── p0003_79876_jpg_right_grid_overlay.png
│   │   └── ...
│   └── cells/             # Individual cell images for OCR
│       ├── p0003_79876_jpg/
│       │   ├── left_cell_000.png
│       │   ├── left_cell_001.png
│       │   └── ...
│       └── p0006_79951_jpg/
│           └── ...
└── README.md      # This file
```

## Usage

To test the pipeline with these samples:

```python
from table_detection import LedgerTableDetector

detector = LedgerTableDetector()
results = detector.process_batch(
    input_dir="sample_results/input/",
    output_dir="sample_results/output/",
    save_cell_images=True,
    save_debug_overlays=True
)
```