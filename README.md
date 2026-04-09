# 🎭 Facial Emotion Recognition using SVM

## 📌 Overview

This project implements a **Facial Emotion Recognition system** using **Support Vector Machine (SVM)**. The model classifies human emotions from facial images into seven categories:

* Angry
* Disgust
* Fear
* Happy
* Neutral
* Sad
* Surprise

The pipeline includes **data preprocessing, augmentation, feature extraction (HOG), dimensionality reduction (PCA), data balancing (SMOTE), and model optimization using GridSearchCV**.

---

## 📂 Dataset

* Dataset used: **FER2013**
* Contains grayscale facial images categorized into 7 emotions
* Dataset is **NOT included in this repository** due to size limitations

### 📥 How to get dataset

Download from Kaggle:

```
https://www.kaggle.com/datasets/msambare/fer2013
```

Update dataset path in code:

```python
DATASET_PATH = "your/local/path/to/dataset"
```

---

## ⚙️ Installation

Install required dependencies:

```bash
pip install scikit-learn==1.3.2 imbalanced-learn==0.11.0 opencv-python matplotlib seaborn albumentations scikit-image tqdm joblib
```

---

## 🚀 Pipeline

### 1. Data Exploration

* Count images per class
* Visualize class distribution

### 2. Data Augmentation

* Horizontal flip
* Rotation
* Brightness & contrast adjustment
* Noise addition

### 3. Preprocessing

* Face detection using Haar Cascade
* Convert to grayscale
* Resize to 64×64

### 4. Feature Extraction

* HOG (Histogram of Oriented Gradients)

### 5. Dimensionality Reduction

* PCA (150 components)

### 6. Data Balancing

* SMOTE applied to minority class

### 7. Model Training

* Algorithm: **Support Vector Machine (SVM)**
* Hyperparameter tuning using **GridSearchCV**
* Cross-validation: 5-fold Stratified

### 8. Evaluation

* Classification Report
* Confusion Matrix
* Visualization of predictions

---

## 📊 Results

* Optimized SVM parameters found using GridSearchCV
* Performance evaluated using:

  * Accuracy
  * Precision, Recall, F1-score
* Confusion matrix visualization included

---

## 📁 Project Structure

```
├── augmented_images/
├── train/
├── test/
├── best_svm_model.pkl
├── main.ipynb / script.py
└── README.md
```

---

## 💾 Model Saving

Best model is saved as:

```
best_svm_model.pkl
```

Load model:

```python
import joblib
model = joblib.load('best_svm_model.pkl')
```

---

## ⚠️ Notes

* Dataset is excluded due to GitHub file size limits
* Make sure dataset path is correctly set before running
* Training may take time due to GridSearchCV

---

## 🔮 Future Improvements

* Use Deep Learning (CNN) for better accuracy
* Real-time emotion detection via webcam
* Deploy as web application

---

## ⭐ If you found this useful

Give this repo a star ⭐
