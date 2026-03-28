# Bone Age Prediction from X-Ray Images

## 📋 Project Overview
This project aims to predict the bone age of individuals from hand X-ray images and discretize the predicted bone ages into defined developmental categories. By leveraging Deep Learning for automated feature extraction and discrete Machine Learning models for final prediction, this project demonstrates a highly robust hybrid approach to medical image analysis.

### Methodology
1. **Feature Extraction:** A pre-trained **ResNet50 (Convolutional Neural Network)** is used to extract high-level visual features from the X-ray images. CNNs are highly effective at learning to "see" bone structures, heavily outperforming manual feature descriptors (like HOG) and leading to significantly lower errors and higher accuracy.
2. **Task A (Regression):** A **Gradient Boosting Regressor** is trained on the extracted CNN features (combined with patient gender information) to predict the exact bone age continuously in months.
3. **Task B (Classification):** A **Support Vector Machine (SVM)** is trained on the CNN features to classify patients into distinct developmental stages based on their bone age.

---

## 📂 Repository Structure

When adding this project to your GitHub repository, it is recommended to maintain the following structure. **Note:** Datasets, cache, and generated CSVs have been deliberately excluded (via `.gitignore`) to keep the repository clean, lightweight, and to comply with GitHub's file size limits.

### Files to Include ✅
*   `Project_Boneage.ipynb`: The main executable Jupyter Notebook containing the end-to-end data pipeline, feature extraction, model training, and evaluation code.
*   `PRML-report.pdf`: The detailed project report documenting the theoretical background, methodology, and comprehensive results limitly.
*   `PRML_COURSE_PROJECT.pdf`: The official course project guidelines and problem statement specification.
*   `PRML_ppt.pptx` & `slides/`: Presentation materials summarizing the project for stakeholders or academic defense.
*   `.gitignore`: Prevents datasets, cache files, and IDE configurations from being tracked by Git.
*   `README.md`: This file, providing a detailed explanation of the project.

### Files to Exclude ❌ *(Already Handled via `.gitignore`)*
*   `boneage-training-dataset/` (Directory): Raw training images.
*   `boneage-test-dataset/` (Directory): Raw testing images.
*   `*.csv` files (`boneage-training-dataset.csv`, `boneage-test-dataset.csv`, `bone_age_predictions.csv`): Large datasets and generated prediction outputs.
*   `prml.pdf`: (A textbook or external large reference material that shouldn't be version-controlled).

---

## 🛠️ Technical Implementation

### 1. Data Preprocessing & Feature Extraction
*   **Images:** X-ray images are loaded, resized to `224x224`, and normalized using ImageNet standard mean and standard deviation.
*   **CNN Model:** A PyTorch **ResNet50** model (pre-trained on ImageNet) is used exclusively as a feature extractor. The final classification head is removed to output a raw 2048-dimensional feature vector per image.
*   **Dimensionality Reduction:** **Principal Component Analysis (PCA)** is applied via scikit-learn to the scaled CNN features to retain 95% of the variance. This abstracts the data, speeding up downstream training while preserving critical information.
*   **Multimodal Input:** The patient's **Gender** (binary: Male=1, Female=0) is concatenated with the PCA-reduced image features forming the final dataset input matrix.

### 2. Age Categories (Classification Staging)
The continuous bone age (in months) is natively discretized into four specific developmental classes for Task B classification:
*   **Class 0:** Infant (0-3 years / 0-36 months)
*   **Class 1:** Child (3-10 years / 36-120 months)
*   **Class 2:** Puberty (10-15 years / 120-180 months)
*   **Class 3:** Young Adult (15+ years / 180+ months)

### 3. Model Training & Validation
*   **Regression (Gradient Boosting Regressor):** Trained using 500 estimators, a learning rate of 0.05, and a max depth of 5. The model relies on scikit-learn and is thoroughly numerically evaluated using Mean Absolute Error (MAE), Mean Squared Error (MSE), Root Mean Squared Error (RMSE), and R² Score.
*   **Classification (SVM):** Evaluated strictly using Accuracy, Confusion Matrix, Classification Report, and Cohen's Kappa Score.

---

## 🚀 How to Run the Project

### Prerequisites
The project relies on a standard Data Science stack across PyTorch and scikit-learn. Install the required libraries globally or inside a virtual environment:
```bash
pip install numpy pandas matplotlib seaborn scikit-learn torch torchvision pillow tqdm joblib opencv-python
```

### Execution Steps
1.  **Dataset Preparation:** Download the RSNA Bone Age dataset. Place the images in the respective `boneage-training-dataset` and `boneage-test-dataset` directories. Ensure the CSV ground truth files are in the root directories relative to the execution runtime.
2.  **Configuration:** Update the `CONFIG` dictionary dynamically in the first cell of `Project_Boneage.ipynb` to specifically point to your local machine's dataset path.
3.  **Run the Notebook:** Execute the cells sequentially via Jupyter or Kaggle.
    *   The notebook will automatically extract deep visual features utilizing PyTorch batches on a GPU (if available) or fallback to CPU seamlessly.
    *   Following that, it applies StandardScaler, standard PCA, and trains the subsequent Machine Learning models automatically using scikit-learn.
4.  **Outputs:** The execution directly provisions a `results/` directory where the serialized trained models (e.g., `gb_regressor.joblib`), evaluation metric logs (`regression_metrics.txt`), and visualization performance plots (`regression_plot.png`) are persistently saved.

---

## 📊 Results Summary
*Example validation performance generated from the Gradient Boosting Regressor architecture:*
*   **Mean Absolute Error (MAE):** ~16.03 months
*   **Root Mean Squared Error (RMSE):** ~20.85 months
*   **R² Score:** ~0.7424
These metrics explicitly demonstrate that hybrid models successfully combining deep visual feature extraction layers alongside robust gradient boosting ensembles are highly capable of navigating complex medical regression tasks like generalized bone age estimation.
