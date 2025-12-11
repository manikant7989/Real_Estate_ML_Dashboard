# Scripts/regression_model_debug.py
import pandas as pd
import numpy as np
import joblib, sys, os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("== Regression debug script starting ==")

# 1) Load dataset
csv_path = "Data/cleaned_real_estate.csv"
print("Loading:", csv_path)
try:
    df = pd.read_csv(csv_path)
except Exception as e:
    print("Failed to read CSV:", e)
    sys.exit(1)

print("Loaded df shape:", df.shape)
print("Columns (first 30):", list(df.columns)[:30])

# 2) Check required columns exist
required = [
    "Price_in_Lakhs","Size_in_SqFt","BHK","Age_of_Property",
    "Nearby_Schools","Nearby_Hospitals","Amenity_Count","Infra_Score","Floor_Ratio",
    "Future_Price_5Y"
]
missing = [c for c in required if c not in df.columns]
if missing:
    print("ERROR: missing required columns:", missing)
    sys.exit(1)
print("All required columns present.")

# 3) Quick sample stats
print("Price_in_Lakhs stats:", df["Price_in_Lakhs"].describe().to_dict())
print("Future_Price_5Y stats:", df["Future_Price_5Y"].describe().to_dict())

# 4) Prepare X,y
features = [
    "Price_in_Lakhs","Size_in_SqFt","BHK","Age_of_Property",
    "Nearby_Schools","Nearby_Hospitals","Amenity_Count","Infra_Score","Floor_Ratio"
]
X = df[features].copy()
y = df["Future_Price_5Y"].copy()

print("X shape, y shape:", X.shape, y.shape)
print("Any NA in X?", X.isna().any().any(), "Any NA in y?", y.isna().any())

# 5) Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("Split sizes ->", X_train.shape, X_test.shape, y_train.shape, y_test.shape)

# 6) Train small quick model (use small forest for speed)
print("Training LinearRegression...")
lr = LinearRegression()
lr.fit(X_train, y_train)
lr_preds = lr.predict(X_test)
print("Linear finished.")

print("Training RandomForestRegressor (50 trees, quick)...")
rf = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
rf_preds = rf.predict(X_test)
print("RandomForest finished.")

# 7) Evaluate
def evaluate(name, true, pred):
    mae = mean_absolute_error(true, pred)
    rmse = np.sqrt(mean_squared_error(true, pred))
    r2 = r2_score(true, pred)
    print(f"\n{name} -> MAE: {mae:.4f}, RMSE: {rmse:.4f}, R2: {r2:.6f}")

evaluate("LinearRegression", y_test, lr_preds)
evaluate("RandomForest50", y_test, rf_preds)

# 8) Save best model (RF)
out_path = "Models/rf_regressor_model_debug.pkl"
os.makedirs(os.path.dirname(out_path), exist_ok=True)
joblib.dump(rf, out_path)
print("Saved RandomForest to", out_path)

print("== Debug script finished ==")
