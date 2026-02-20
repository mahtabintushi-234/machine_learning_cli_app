# Author: Mahtabin Tushi
# Date: 2026-02-19
# Sources:
# - Custom implementation based on standard machine learning pipelines in scikit-learn.
# - California Housing dataset from sklearn.datasets: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html
# - Phishing Website Dataset (Kaggle): https://www.kaggle.com/datasets/akashkr/phishing-website-dataset
import csv
import os
import pickle
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
import utils.transport
import utils.session
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix
)

# ============================================================
# Utility: Save model to a file using pickle
# ============================================================
def save_model(model, filename):
    """
    Save the trained model (including preprocessing pipeline) to a file.
    
    Args:
    - model: The trained machine learning model (pipeline).
    - filename: The filename to save the model to.
    """
    with open(filename, "wb") as f:
        pickle.dump(model, f)  # Serialize the model into the file
    print(f"\nModel saved to: {filename}\n")  # Inform the user that the model has been saved


# ============================================================
# Utility: Load model from a file using pickle
# ============================================================
def load_model(filename):
    """
    Load a trained model from a pickle file.
    
    Args:
    - filename: The file where the model is saved.
    
    Returns:
    - The trained model or None if the model file is not found.
    """
    if not os.path.exists(filename):  # Check if the file exists
        print("Model not found. Please train the model first.\n")
        return None
    with open(filename, "rb") as f:
        return pickle.load(f)  # Load the model from the pickle file


# ============================================================
# REGRESSION: Train California Housing model
# ============================================================
def train_regression():
    """
    Train a regression model on the California Housing dataset to estimate
    median house values based on neighborhood features.
    """
    print("\nLoading California Housing dataset...")

    data = fetch_california_housing()  # Load the dataset
    X = data.data  # Features
    y = data.target  # Target (median house value)
    feature_names = data.feature_names  # Feature names

    # Split the data into training and test sets (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Create a pipeline with StandardScaler (for scaling features) and LinearRegression
    pipeline = Pipeline([
        ("scaler", StandardScaler()),  # Scale the features to have mean=0 and variance=1
        ("model", LinearRegression())  # Linear Regression model
    ])

    print("Training regression model...")
    pipeline.fit(X_train, y_train)  # Train the model

    # Make predictions on the test set
    preds = pipeline.predict(X_test)

    # Print model evaluation metrics
    print("\nRegression Metrics:")
    print(f"MAE: {mean_absolute_error(y_test, preds):.4f}")  # Mean Absolute Error
    print(f"MSE: {mean_squared_error(y_test, preds):.4f}")  # Mean Squared Error
    print(f"R2 : {r2_score(y_test, preds):.4f}")  # R-squared

    # Save the trained model to a file
    save_model(pipeline, "regression_california_linear.pkl")


# ============================================================
# REGRESSION: Predict using a trained model
# ============================================================
def predict_regression():
    """
    Use a trained regression model to predict the median house value
    based on user inputs for each feature.
    """
    model = load_model("regression_california_linear.pkl")  # Load the trained model
    if model is None:
        return  # If model doesn't exist, return without prediction

    data = fetch_california_housing()  # Load the dataset again for feature names
    feature_names = data.feature_names

    print("\nEnter values for each feature:")
    user_input = []  # List to store the user's input for each feature

    # Collect user input for each feature and ensure the input is numeric
    for feature in feature_names:
        while True:
            try:
                val = float(input(f"{feature}: "))  # Ask the user for each feature's value
                user_input.append(val)  # Append the value to the list
                break
            except ValueError:
                print("Please enter a valid number.")  # Prompt again if the input is invalid

    # Use the trained model to predict the house value based on user input
    prediction = model.predict([user_input])[0]
    print(f"\nEstimated Median House Value: {prediction:.4f}\n")  # Print the predicted value


# ============================================================
# CLASSIFICATION: Load phishing CSV data (without pandas)
# ============================================================
def load_phishing_csv(csv_path="dataset.csv"):
    """
    Load and parse the phishing dataset (CSV format) without using pandas.
    
    Args:
    - csv_path: The path to the CSV file containing the phishing dataset.
    
    Returns:
    - X: Feature matrix (list of lists).
    - y: Target vector (list of labels).
    - feature_names: List of feature names (column headers excluding index and target).
    """
    if not os.path.exists(csv_path):
        print("CSV file not found. Please place dataset.csv in the same folder.\n")
        return None, None, None

    with open(csv_path, "r") as f:
        reader = csv.reader(f)
        rows = list(reader)

    header = rows[0]  # Extract header (feature names)

    # Drop the index column (first column) from the header
    header = header[1:]

    # Identify the target column (last column)
    target_col = header[-1]

    X = []  # List to store features
    y = []  # List to store labels

    # Parse the data from the CSV (excluding index and target columns)
    for row in rows[1:]:
        row = row[1:]  # Drop the index column
        features = list(map(float, row[:-1]))  # Convert feature values to float
        label = int(row[-1])  # Convert label (target) to integer

        X.append(features)  # Append features to X
        y.append(label)  # Append label to y

    feature_names = header[:-1]  # All columns except the target column

    return X, y, feature_names


# ============================================================
# CLASSIFICATION: Train model
# ============================================================
def train_classification():
    """
    Train a classification model (KNN, SVM, or Decision Tree) on the phishing dataset.
    """
    print("\nChoose classifier:")
    print("1) KNN")
    print("2) SVM")
    print("3) Decision Tree")

    choice = input("> ")  # User selects classifier

    if choice not in ["1", "2", "3"]:
        print("Invalid choice.\n")
        return

    # Load the phishing dataset
    X, y, feature_names = load_phishing_csv()
    if X is None:
        return

    # Split data into training and test sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Initialize the model based on user's choice
    if choice == "1":
        #KNN
        while True:
           try:
            k = int(input("Enter k (number of neighbors): "))  # Hyperparameter for KNN
            if k <= 0:
                print("k must be a positive integer.")
                continue
            break
           except ValueError:
            print("Please enter a valid integer for k.")

        model = KNeighborsClassifier(n_neighbors=k)
        filename = "classification_phishing_knn.pkl"
    elif choice == "2":
        #SVM
        while True:
           try:
            C = float(input("Enter C value for SVM: ")) # Hyperparameter for SVM
            if C <= 0:
                print("C must be a positive number.")
                continue
            break
           except ValueError:
            print("Please enter a valid numeric value for C.")

        model = SVC(C=C)
        filename = "classification_phishing_svm.pkl"
    else:
        #Decision Tree
        while True:
           try:
            depth = int(input("Enter max_depth for Decision Tree: ")) # Hyperparameter for Decision Tree
            if depth <= 0:
                print("max_depth must be a positive integer.")
                continue
            break
           except ValueError:
            print("Please enter a valid integer for max_depth.")
 
        model = DecisionTreeClassifier(max_depth=depth)
        filename = "classification_phishing_dt.pkl"

    # Create a pipeline with StandardScaler (for scaling) and the chosen model
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", model)
    ])

    print("\nTraining classification model...")
    pipeline.fit(X_train, y_train)  # Train the model

    # Evaluate the model's performance
    preds = pipeline.predict(X_test)
    print("\nTest Metrics:")
    print(f"Accuracy : {accuracy_score(y_test, preds):.4f}")
    print(f"Precision: {precision_score(y_test, preds):.4f}")
    print(f"Recall   : {recall_score(y_test, preds):.4f}")
    print(f"F1-score : {f1_score(y_test, preds):.4f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, preds))

    # Save the trained model
    save_model(pipeline, filename)


# ============================================================
# CLASSIFICATION: Predict with trained model
# ============================================================
def predict_classification():
    """
    Use a trained classification model to predict whether a website is phishing or legitimate.
    """
    print("\nChoose classifier model to load:")
    print("1) KNN")
    print("2) SVM")
    print("3) Decision Tree")

    choice = input("> ")

    filenames = {
        "1": "classification_phishing_knn.pkl",
        "2": "classification_phishing_svm.pkl",
        "3": "classification_phishing_dt.pkl"
    }

    if choice not in filenames:
        print("Invalid choice.\n")
        return

    # Load the model
    model = load_model(filenames[choice])
    if model is None:
        return

    # Load the phishing dataset
    X, y, feature_names = load_phishing_csv()
    if X is None:
        return

    print("\nEnter feature values:")
    user_input = []  # List to store the user's input for each feature

    # Collect user input for each feature
    for feature in feature_names:
        while True:
            try:
                val = float(input(f"{feature}: "))  # Ask for the feature's value
                user_input.append(val)  # Append the value to the list
                break
            except ValueError:
                print("Please enter a valid number.")  # Prompt again if input is invalid

    # Make a prediction using the trained model
    prediction = model.predict([user_input])[0]

    # Output the result
    if prediction == 1:
        label = "phishing"
    else:
        label = "legitimate"

    print(f"\nPrediction: {label}\n")


# ============================================================
# MAIN MENU
# ============================================================
def main():
    """
    Main function to run the CLI app.
    """
    print("Welcome to the ML CLI App\n")

    while True:
        print("Choose task:")
        print("1) Regression (estimate a number)")
        print("2) Classification (phishing detection)")
        print("3) Exit")

        task = input("> ")

        if task == "1":
            print("\n1) Train model")
            print("2) Use model for prediction")
            option = input("> ")

            if option == "1":
                train_regression()  # Train the regression model
            elif option == "2":
                predict_regression()  # Make predictions with the regression model
            else:
                print("Invalid option.\n")

        elif task == "2":
            print("\n1) Train model")
            print("2) Use model for prediction")
            option = input("> ")

            if option == "1":
                train_classification()  # Train the classification model
            elif option == "2":
                predict_classification()  # Make predictions with the classification model
            else:
                print("Invalid option.\n")

        elif task == "3":
            print("Goodbye!")  # Exit the program
            break

        else:
            print("Invalid choice.\n")  # Handle invalid input


if __name__ == "__main__":
    main()  # Run the program 