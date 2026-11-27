# T2 - Data Collection, Cleaning and Preparation

## 1. Dataset source

- Dataset: Caltech Camera Traps (CCT)
- Provider: LILA BC
- Original dataset: 243,100 image records
- Original camera locations: 140
- Original categories: 22 (21 animal categories + empty)
- Image source: LILA Google Cloud Storage
- License: CDLA-Permissive-1.0

## 2. Metadata inspection

The original image-level metadata and annotations were inspected.

Checks performed:
- Duplicate image IDs: 0
- Duplicate filenames: 0
- Duplicate annotation IDs: 0
- Missing image references: 0
- Unknown category references: 0
- Missing image dimensions: 0
- Invalid image dimensions: 0
- Missing filenames, locations or sequence IDs: 0

Repeated annotations for the same image-category pair were identified.
Duplicate image-category associations were removed from the derived
label table without modifying the original annotation file.

Images with more than one distinct category were excluded from the
single-label classification subset.

One unparseable capture-date value was identified in the original
metadata. Its original value was preserved rather than fabricated.

## 3. Selected classes

Ten categories were retained:

- bird: 500 images
- bobcat: 500 images
- coyote: 500 images
- deer: 500 images
- empty: 500 images
- fox: 500 images
- opossum: 500 images
- rabbit: 500 images
- raccoon: 500 images
- skunk: 500 images

The 'empty' category represents images without an animal.
It is a negative class, not an animal species.

## 4. Camera-based data splitting

The initial split was performed using camera location as the grouping
variable, with a fixed random seed (42).

- Training cameras: 98
- Validation cameras: 21
- Test cameras: 21

No camera location is shared between the three subsets.
No sequence is shared between the three subsets.

The initial camera-level split did not produce exact image proportions
because camera locations contain different numbers of images.

A balanced sample was therefore selected from the resulting subsets.

## 5. Final balanced dataset

Total images: 5000

- Training: 3500 images
- Validation: 750 images
- Test: 750 images

Each of the ten categories contains:
- 350 training images
- 75 validation images
- 75 test images
- 500 images in total

Random sampling seed: 42.

## 6. Image downloading and integrity verification

Only the selected 5,000 JPEG images were downloaded.

Integrity verification results:
- Valid images: 5,000
- Corrupted images: 0
- Missing images: 0
- Unexpected files: 0
- Incorrect image dimensions: 0

All 5,000 selected image files passed the verification checks.

## 7. Output files

- data/metadata/cct_selected_5000_metadata.csv
- data/raw/images/
- reports/image_integrity_report.csv

## 8. Reproducibility

The random seed used for splitting and sampling was 42.
The original metadata was preserved.
The selected metadata and integrity report were saved separately.