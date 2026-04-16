import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle
import os

def train():
    data_path = 'data/ship_encounters.csv'
    if not os.path.exists(data_path):
        print(f"Dataset not found at {data_path}. Please run dataset_generator.py first.")
        return

    print("Loading data...")
    df = pd.read_csv(data_path)

    # Features: coordinates, speeds, headings
    feature_cols = [
        'Ship_A_X', 'Ship_A_Y', 'Ship_A_SOG', 'Ship_A_COG',
        'Ship_B_X', 'Ship_B_Y', 'Ship_B_SOG', 'Ship_B_COG'
    ]
    X = df[feature_cols]
    y = df['Risk']

    print("Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("Training Random Forest Classifier...")
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    print("Evaluating model...")
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nAccuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    # Features importance
    importances = model.feature_importances_
    for name, imp in zip(feature_cols, importances):
        print(f"{name}: {imp:.4f}")

    # Save the model
    os.makedirs('models', exist_ok=True)
    model_path = 'models/model.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"\nModel saved successfully to {model_path}")

if __name__ == "__main__":
    train()
