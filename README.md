# Animal Species Recognition Using Camera-Trap Images

## 1. Project Overview

This project aims to develop an automatic animal species recognition system using camera-trap images.

The main dataset is Caltech Camera Traps (CCT), provided through LILA BC.

## 2. Dataset

A balanced subset of 5,000 images was selected.

The subset contains 10 categories:

- Bird
- Bobcat
- Coyote
- Deer
- Empty
- Fox
- Opossum
- Rabbit
- Raccoon
- Skunk

The `empty` category represents images without an animal.

Each category contains 500 images.

### Dataset split

| Subset | Images | Percentage |
|---|---:|---:|
| Training | 3,500 | 70% |
| Validation | 750 | 15% |
| Test | 750 | 15% |
| **Total** | **5,000** | **100%** |

The split was performed by camera location to prevent camera and sequence leakage. A balanced sample was then selected from each subset.

## 3. Data Preparation

The preparation workflow includes:

- Metadata and annotation inspection.
- Selection of 10 categories.
- Camera-based data splitting.
- Balanced sampling of 5,000 images.
- Selective image downloading.
- Image integrity and dimension verification.

## 4. Project Structure

- `data/metadata/`: selected dataset metadata.
- `data/raw/images/`: downloaded images (local, not tracked by Git).
- `docs/`: dataset preparation and license documentation.
- `reports/`: image integrity verification report.
- `02_data_collection_cleaning.ipynb`: data preparation notebook.
- `download_dataset.py`: script to download the selected 5,000 images.
- `requirements.txt`: Python dependencies.

## 5. Installation

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## 6. Downloading the Dataset Images

The selected image files are not stored directly in this Git repository because of their size.

The CSV file contains the exact filenames, categories, and dataset splits of the 5,000 selected images.

To download these images without running the complete preparation notebook, execute:

```bash
python download_dataset.py
```

The script reads:

`data/metadata/cct_selected_5000_metadata.csv`

It downloads the corresponding images from the public Caltech Camera Traps image storage provided by LILA BC and saves them in:

`data/raw/images/`

Already downloaded and valid images are skipped.

**Note:** An active internet connection is required to download the images.

## 7. Reproducibility

Random seed: `42`.

Selected metadata: `data/metadata/cct_selected_5000_metadata.csv`

Integrity report: `reports/image_integrity_report.csv`

Preparation notebook: `02_data_collection_cleaning.ipynb`

The original images are not stored in this Git repository. They can be retrieved using `download_dataset.py` or by following the image downloading procedure documented in the preparation notebook.

## 8. License and Citation

Consult `docs/DATA_LICENSES.md` before using or redistributing the dataset.

Dataset source: [Caltech Camera Traps – LILA BC](https://lila.science/datasets/caltech-camera-traps)

License: CDLA-Permissive-1.0.

## 9. Academic Project

Master 2 - I2A

Automatic animal species recognition using camera-trap images.
