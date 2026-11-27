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

The empty category represents images without an animal.

Each category contains 500 images.

### Dataset split

| Subset | Images | Percentage |
|---|---:|---:|
| Training | 3,500 | 70% |
| Validation | 750 | 15% |
| Test | 750 | 15% |
| Total | 5,000 | 100% |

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
- `02_data_collection_cleaning.ipynb/`: data preparation notebooks.
- `reports/`: integrity verification report.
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

## 6. Reproducibility

Random seed: 42.

Selected metadata:
`data/metadata/cct_selected_5000_metadata.csv`

Integrity report:
`reports/image_integrity_report.csv`

Preparation notebook:
`02_data_collection_cleaning.ipynb`

The original images are not stored in this Git repository. They must be obtained from the official dataset source.

## 7. License and Citation

Consult `docs/DATA_LICENSES.md` before using or redistributing the dataset.

## 8. Academic Project

Master 2 - I2A

Automatic animal species recognition using camera-trap images.
