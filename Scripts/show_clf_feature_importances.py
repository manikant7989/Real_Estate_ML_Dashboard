import joblib, pandas as pd
clf = joblib.load("Models/rf_classifier_model.pkl")
df = pd.read_csv("Data/cleaned_real_estate.csv")
features = ["Price_in_Lakhs","Size_in_SqFt","BHK","Age_of_Property","Nearby_Schools","Nearby_Hospitals","Amenity_Count","Infra_Score","Floor_Ratio"]
imps = getattr(clf, "feature_importances_", None)
if imps is None:
    print("No feature_importances_ available")
else:
    fi = pd.DataFrame({"feature":features, "importance":imps}).sort_values("importance", ascending=False)
    print(fi.to_string(index=False))
    fi.to_csv("Models/classifier_feature_importances.csv", index=False)
    print("Saved Models/classifier_feature_importances.csv")
