
# Machine Learning CLI App
Intro to Artificial Intelligence – Assignment 2 
Author: **Mahtabin Tushi**  
Date: **2026‑02‑19**

## Overview

This Python program implements a command-line interface (CLI) for machine learning tasks. It allows users to choose between two types of machine learning tasks:

1. **Regression:** Predicts a continuous value, such as the median house value based on various neighborhood features (California Housing dataset).
2. **Classification:** Classifies websites as phishing or legitimate based on feature inputs (Phishing dataset).

The program trains machine learning models, evaluates them, and makes predictions using trained models. It also supports model persistence, saving trained models and pipelines using **Pickle** for later use.

## How to Run

1. Clone or download this repository to your local machine.
2. Install the required libraries by running:
   ```bash
   pip install scikit-learn
````

3. Run the Python program:

   ```bash
   python ml_Cli.py
   ```

## Menu Flow

1. **Choose task:**

   * **1) Regression** - Predict a continuous value (median house value).
   * **2) Classification** - Classify websites as phishing or legitimate.
   * **3) Exit** - Exit the program.

2. After selecting **Regression** or **Classification**, the user can choose to:

   * **1) Train a model** - Train the model using the selected dataset.
   * **2) Use a trained model for prediction** - Make predictions using a pre-trained model.

### Regression vs Classification

* **Regression** uses the **California Housing dataset** and employs Linear Regression for prediction.
* **Classification** uses a **Phishing Website dataset** (downloaded from Kaggle) and supports three classification models: KNN, SVM, and Decision Trees.

## Datasets Used

### California Housing Dataset (Regression):

* The **California Housing dataset** is a dataset from `sklearn` that contains information about different California districts and their respective median house values.
* This dataset is used for training the regression model to estimate the median house value based on neighborhood features such as population, median income, etc.

### Phishing Website Dataset (Classification):

* The **Phishing Website dataset** is available on Kaggle and contains features related to websites, with the goal of classifying them as either phishing (1) or legitimate (0).
* The dataset can be downloaded from [Kaggle's phishing dataset](https://www.kaggle.com/datasets/akashkr/phishing-website-dataset?resource=download).
* The program reads the dataset without using `pandas` by utilizing Python's `csv` module.

## Models Implemented

The following machine learning models are implemented:

* **Linear Regression** for the regression task (predicting house values).
* **K-Nearest Neighbors (KNN)** for classification.
* **Support Vector Machine (SVM)** for classification.
* **Decision Tree Classifier** for classification.

For the **classification** task, the program prompts the user for the following hyperparameters:

* **KNN**: `k` (the number of neighbors to consider).
* **SVM**: `C` (penalty parameter).
* **Decision Tree**: `max_depth` (maximum depth of the tree).

## Model Persistence (Pickle)

After training the models, the entire **pipeline** (scaler + model) is saved using **Pickle**. This allows for easy model reuse without retraining. The following steps happen:

* **Training**: The model is trained on the dataset.
* **Saving**: The trained model is saved to a `.pkl` file using Pickle.
* **Loading**: The model is loaded from the `.pkl` file for later predictions.

**Why Pickle?**

* **Consistency:** By saving both the model and the preprocessing pipeline, we ensure that the same scaling and transformations applied during training are also applied during prediction.
* **Reusability:** Pickle allows you to save the trained model and reuse it without retraining, making the process efficient and faster for future predictions.

## Key Considerations

### 1. **Index Column in Dataset:**

The **index column** in the phishing dataset (CSV) is not included in model training. The index serves only as a row identifier and does not contribute to the feature set for classification, so it is dropped.

### 2. **Scaling:**

Scaling is used in the pipeline for models like **KNN** and **SVM**. These models rely on distance measures (e.g., Euclidean distance), so it is important to scale the features to ensure that no single feature dominates the distance computation. Models like **Decision Trees** do not require scaling, but it is still applied to maintain consistency across all models.

### 3. **Why Saving the Pipeline Using Pickle is Important:**

Saving the entire pipeline (scaling + model) ensures that all preprocessing steps are preserved. This is crucial when applying the model to new data, as the same transformations (such as scaling) need to be applied to the data before making predictions. Additionally, using Pickle allows you to easily save and load models, making it possible to reuse them without retraining.

## Example Menu Flow

### Regression Task:

```bash
Choose task:
1) Regression (estimate a number)
2) Classification (phishing detection)
3) Exit
> 1

1) Train model
2) Use model for prediction
> 1

Training regression model...
Regression Metrics:
MAE: 0.5297
MSE: 0.4084
R2 : 0.7782

Model saved to: regression_california_linear.pkl
```

### Classification Task:

```bash
Choose task:
1) Regression (estimate a number)
2) Classification (phishing detection)
3) Exit
> 2

Choose classifier:
1) KNN
2) SVM
3) Decision Tree
> 1

Enter k (number of neighbors):
> 5

Training classification model...
Test Metrics:
Accuracy : 0.9567
Precision: 0.9734
Recall   : 0.9234
F1-score : 0.9484

Confusion Matrix:
[[460  29]
 [  8 498]]

Model saved to: classification_phishing_knn.pkl
```

## Conclusion

This Python program provides an easy-to-use CLI for training and using machine learning models for both regression and classification tasks. It leverages popular machine learning libraries like **scikit-learn** and **pickle** for model persistence, ensuring that models can be reused and predictions can be made efficiently.

---
