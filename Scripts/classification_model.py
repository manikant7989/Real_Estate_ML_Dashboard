import pandas as pd
import numpy as np
import joblib, os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

print("\n== Classification Model Training Started ==\n")

# 1) Load dataset
df = pd.read_csv("Data/cleaned_real_estate.csv")
print("Loaded dataset:", df.shape)

# 2) Feature selection and target
features = [
    "Price_in_Lakhs",
    "Size_in_SqFt",
    "BHK",
    "Age_of_Property",
    "Nearby_Schools",
    "Nearby_Hospitals",
    "Amenity_Count",
    "Infra_Score",
    "Floor_Ratio"
]

X = df[features].copy()
y = df["Good_Investment"].copy()

print("Feature matrix shape:", X.shape)
print("Target distribution:\n", y.value_counts())

# 3) Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 4) Train Logistic Regression
log_reg = LogisticRegression(max_iter=1000)
log_reg.fit(X_train, y_train)
log_preds = log_reg.predict(X_test)

# 5) Train Random Forest Classifier
rf_clf = RandomForestClassifier(n_estimators=200, random_state=42)
rf_clf.fit(X_train, y_train)
rf_preds = rf_clf.predict(X_test)

# 6) Evaluation function
def eval_classifier(name, true, pred):
    print(f"\n{name} Results:")
    print("Accuracy :", accuracy_score(true, pred))
    print("Precision:", precision_score(true, pred))
    print("Recall   :", recall_score(true, pred))
    print("F1-score :", f1_score(true, pred))
    print("Confusion Matrix:\n", confusion_matrix(true, pred))

# 7) Print evaluations
eval_classifier("Logistic Regression", y_test, log_preds)
eval_classifier("Random Forest Classifier", y_test, rf_preds)

print("\nClassification Report (Random Forest):")
print(classification_report(y_test, rf_preds))

# 8) Save best model (RF)
os.makedirs("Models", exist_ok=True)
joblib.dump(rf_clf, "Models/rf_classifier_model.pkl")
print("\nSaved best classifier model to Models/rf_classifier_model.pkl")

print("\n== Classification Model Training Complete ==\n")
