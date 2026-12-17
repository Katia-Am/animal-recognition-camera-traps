# Animal Species Recognition Using Camera-Trap Images

## 1. Project Overview

This project focuses on the automatic recognition of animal species using images collected by camera traps.

Camera traps capture large numbers of wildlife images. Manually analyzing these images is time-consuming, so this project explores machine learning and deep learning techniques to automatically classify animal species.

The project compares different approaches, from traditional machine learning to deep learning and ensemble methods, and provides a simple interface to test animal image classification.

## 2. Dataset

The project uses a selected subset of the Caltech Camera Traps (CCT) dataset, distributed by LILA BC.

- Original dataset: approximately 243,100 image records.
- Selected images: 5,000.
- Number of categories: 10.
- Images per category: 500.

### Selected Categories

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

The "empty" category represents images without visible animals.

### Dataset Split

The selected images are divided into three sets:

| Set | Images | Percentage |
|---|---:|---:|
| Training | 3,500 | 70% |
| Validation | 750 | 15% |
| Testing | 750 | 15% |
| Total | 5,000 | 100% |

The data is split by camera location to reduce data leakage between training, validation, and testing.

Dataset source: https://lila.science/datasets/caltech-camera-traps

License: CDLA-Permissive-1.0.

## 3. Project Tasks

The project is divided into five main tasks:

### T1 – Literature Review and Dataset Selection

- Review existing research on automatic animal recognition.
- Compare available animal image datasets.
- Study dataset licenses.
- Define the categories used in the project.

### T2 – Data Collection, Cleaning and Preparation

- Inspect image metadata and annotations.
- Select 10 categories with 500 images each.
- Clean and prepare the metadata.
- Split the dataset into training, validation, and testing sets.
- Download and verify the selected images.

### T3 – Traditional Machine Learning (HOG and LBP)

- Extract image features using HOG and LBP.
- Train and compare SVM and Random Forest classifiers.
- Evaluate model performance using classification metrics.

### T4 – Deep Learning

- Experiment with transfer learning using ResNet18.
- Train a convolutional autoencoder.
- Explore self-supervised learning using DINO.
- Compare the models using validation and test results.

### T5 – Ensemble Learning and Demonstration Interface

- Implement AdaBoost and Stacking.
- Optimize model hyperparameters.
- Compare the different approaches.
- Develop a Streamlit interface to test image classification.

### Team Members and Responsibilities

Each group member was assigned a primary responsibility:

| Group Member | Main Responsibility |
|---|---|
| Flici Kenza | T1 – Literature Review and Dataset Selection |
| Amirat Katia | T2 – Data Collection, Cleaning and Preparation |
| Aissou Chaima | T3 – Traditional Machine Learning (HOG and LBP) |
| Hadj Rabia Imene | T4 – Deep Learning |
| Meghari Nouha | T5 – Ensemble Learning and Demonstration Interface |

## 4. Methods and Technologies

The project uses the following technologies:

- Python – Main programming language.
- Pandas and NumPy – Data processing and numerical operations.
- Pillow – Image validation and processing.
- Scikit-learn – Traditional machine learning and evaluation.
- PyTorch – Deep learning experiments.
- HOG and LBP – Image feature extraction.
- ResNet18 and DINO – Deep learning models.
- AdaBoost and Stacking – Ensemble learning methods.
- Streamlit – Interactive demonstration interface.
- Google Colab – Deep learning experiments using GPU.
- Git and GitHub – Version control and project collaboration.

## 5. Experimental Results

Several approaches were evaluated using Accuracy and F1-score.

The best overall result was obtained with DINO using fine-tuning.

| Model | Test Accuracy | Macro F1-score |
|---|---:|---:|
| HOG + Random Forest | 29.47% | 0.2665 |
| LBP + AdaBoost | 18.40% | 0.1738 |
| LBP + Stacking | 17.33% | 0.1660 |
| ResNet18 (Fine-tuning) | 42.80% | 0.417 |
| DINO (Linear Probing) | 47.20% | 0.470 |
| DINO (Fine-tuning) | 58.53% | 0.587 |

These results show that the deep learning approaches, particularly DINO with fine-tuning, achieved better performance than the traditional machine learning and ensemble approaches in the reported experiments.

## 6. Demonstration Interface

A web interface was developed using Streamlit.

It allows users to:

1. Upload an animal image.
2. Process the image.
3. Extract LBP features.
4. Load the trained Stacking model.
5. Obtain and display the predicted category.

The demonstration uses the following trained model:

`results/models/stacking_lbp.joblib`

The main application file is:

`app/app.py`

## 7. Project Structure

The main project structure on GitHub is organized as follows:

```text
animal-recognition-camera-traps/
│
├── app/
├── data/
│   └── metadata/
│
├── docs/
├── ensemble/
├── features/
├── models/
├── reports/
├── results/
│
├── 02_data_collection_cleaning.ipynb
├── 03_transfer_learning.ipynb
├── download_dataset.py
├── train_ensembles.py
├── requirements.txt
├── README.md
├── .gitignore
├── .gitattributes
└── Rapport_projet_RECONNAISSANCE_AUTOMATIQUE_DES_ESPÈCES_ANIMALES.pdf
```

The repository contains separate directories for data preparation, feature extraction, machine learning, deep learning, ensemble methods, results, and the demonstration interface.

The image files are not stored directly in the GitHub repository because of their size. They can be downloaded using the provided dataset download script.

## 8. Installation and Execution

### Requirements

Python 3 and the project dependencies are required.

Install the dependencies using:

```bash
pip install -r requirements.txt
```

### Download the Dataset

The image files are not stored directly in the GitHub repository because of their size.

To download the selected images, run:

```bash
python download_dataset.py
```

### Run the Demonstration Interface

Start the Streamlit application with:

```bash
streamlit run app/app.py
```

Then open the local URL displayed in the terminal.

Note: The demonstration requires the trained Stacking model to be available at `results/models/stacking_lbp.joblib`.

## 9. Limitations and Future Improvements

The experiments revealed several limitations:

- Some animal species are visually difficult to distinguish.
- Image quality, lighting conditions, and backgrounds affect classification.
- Traditional HOG and LBP features have limitations.
- Ensemble methods did not outperform the best deep learning model.

Possible improvements include:

- Exploring additional deep learning architectures.
- Improving image quality and dataset diversity.
- Using object detection before classification.
- Improving the demonstration interface.
- Further analyzing classification errors.

## 10. Conclusion

This project explores different approaches for automatic animal species recognition from camera-trap images.

It combines data preparation, traditional machine learning, deep learning, ensemble methods, and an interactive demonstration interface.

Among the evaluated approaches, DINO with fine-tuning achieved the best overall performance, with 58.53% test accuracy and a 0.587 macro F1-score.

The project provides an experimental foundation for automatic wildlife image classification and highlights the challenges of recognizing animals in real-world camera-trap conditions.
