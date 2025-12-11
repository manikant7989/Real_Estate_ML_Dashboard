import pandas as pd

# === Load Dataset ===
df = pd.read_csv("Data/india_housing_prices.csv")

print("Original Shape:", df.shape)

# === Remove Duplicates ===
duplicates = df.duplicated().sum()
print("Duplicate rows:", duplicates)

if duplicates > 0:
    df.drop_duplicates(inplace=True)
    print("After Duplicate Removal:", df.shape)
else:
    print("No duplicates found")

# === Feature Engineering ===

# 1. Infrastructure Score: avg of nearby schools + hospitals
df['Infra_Score'] = (df['Nearby_Schools'] + df['Nearby_Hospitals']) / 2

# 2. Floor Ratio: current floor / total floors
df['Floor_Ratio'] = df['Floor_No'] / df['Total_Floors']

# 3. Amenity Count: number of amenities
df['Amenity_Count'] = df['Amenities'].apply(lambda x: len(str(x).split(',')))

# === Create Regression Target: Future Price after 5 years ===
growth_rate = 0.08  # 8% annual growth
df['Future_Price_5Y'] = df['Price_in_Lakhs'] * ((1 + growth_rate) ** 5)

# === Create Classification Target: Good Investment ===
# Return in 5 years
df['Return_5Y'] = (df['Future_Price_5Y'] - df['Price_in_Lakhs']) / df['Price_in_Lakhs']

# Good investment conditions:
# - Return >= 30%
# - BHK >= 3
# - Infra Score > 5
df['Good_Investment'] = (
    (df['Return_5Y'] >= 0.30) &
    (df['BHK'] >= 3) &
    (df['Infra_Score'] > 5)
).astype(int)

print("\nGood Investment Distribution:")
print(df['Good_Investment'].value_counts())

# === Save cleaned dataset ===
df.to_csv("cleaned_real_estate.csv", index=False)
print("\nCleaned data saved as cleaned_real_estate.csv")
