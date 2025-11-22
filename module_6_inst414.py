import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import matplotlib.pyplot as plt



# 1. Load data
df = pd.read_csv(r"C:\Users\afaan\SN_OCEAN_2020-2025_noon.csv")

# 2. Parse datetime and keep only true noon records
df["datetime"] = pd.to_datetime(df["Time (UTC)"], format="%d-%b-%y %H:%M:%S")

df["hour"] = df["datetime"].dt.hour
df = df[df["hour"] == 12].copy()              # keep only 12:00 UTC
df = df.drop(columns=["hour"])

# 3. Basic NaN cleanup: drop rows with missing key wave variables
df = df.dropna(subset=["Significant wave height", "Wave period",
                       "Wave from direction"])

# 4. Build today-based features
df["month"] = df["datetime"].dt.month
df["day_of_year"] = df["datetime"].dt.dayofyear

# Wave direction into sin/cos
radians = np.deg2rad(df["Wave from direction"])
df["wave_dir_sin"] = np.sin(radians)
df["wave_dir_cos"] = np.cos(radians)

# Drop rows with missing currents, to keep things simple
df = df.dropna(subset=["North surface currents", "East surface currents"])

# 5. Construct tomorrow's target label
df = df.sort_values("datetime").reset_index(drop=True)

# Today's choppy status
df["is_choppy_today"] = (df["Significant wave height"] >= 0.3).astype(int)

# Tomorrow's choppy status (shifted)
df["tomorrow_is_choppy"] = df["is_choppy_today"].shift(-1)

# Also keep tomorrow's actual wave height for analysis (not used as feature)
df["tomorrow_wave_height"] = df["Significant wave height"].shift(-1)

# Drop last row (no tomorrow)
df = df.dropna(subset=["tomorrow_is_choppy"]).copy()
df["tomorrow_is_choppy"] = df["tomorrow_is_choppy"].astype(int)

# 6. Select features (today only)
feature_cols = [
    "Temperature",
    "Salinity",
    "Significant wave height",     # today's wave height
    "Wave period",
    "wave_dir_sin",
    "wave_dir_cos",
    "North surface currents",
    "East surface currents",
    "month",
    "day_of_year",
]

X = df[feature_cols].copy()
y = df["tomorrow_is_choppy"]

# 7. Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 8. Model: Random Forest classifier
clf = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced",   # helps with class imbalance
)

clf.fit(X_train, y_train)

# 9. Evaluation
y_train_pred = clf.predict(X_train)
y_test_pred = clf.predict(X_test)

train_acc = accuracy_score(y_train, y_train_pred)
test_acc = accuracy_score(y_test, y_test_pred)

print("Train accuracy:", train_acc)
print("Test accuracy:", test_acc)
print("\nClassification report on test set:")
print(classification_report(y_test, y_test_pred))

cm = confusion_matrix(y_test, y_test_pred)
print("Confusion matrix:\n", cm)

# 10. Feature importances
importances = clf.feature_importances_
fi = pd.DataFrame({"feature": feature_cols, "importance": importances})
fi = fi.sort_values("importance", ascending=False)
print("\nFeature importances:")
print(fi)

# 11. Identify misclassified samples
# Build a DataFrame of the test set aligned with the original rows
test_df = df.loc[X_test.index].copy()
test_df["true_label"] = y_test
test_df["pred_label"] = y_test_pred

# Misclassified rows
mis_df = test_df[test_df["true_label"] != test_df["pred_label"]].copy()

print("\nNumber of misclassified test samples:", len(mis_df))

# Columns to inspect for analysis
mis_inspect_cols = [
    "datetime",
    "Temperature",
    "Salinity",
    "Significant wave height",
    "Wave period",
    "Wave from direction",
    "North surface currents",
    "East surface currents",
    "month",
    "day_of_year",
    "tomorrow_wave_height",
    "tomorrow_is_choppy",
    "true_label",
    "pred_label",
]

mis_df_sorted = mis_df.sort_values("datetime")[mis_inspect_cols]

# Print first 5 misclassified samples for the assignment
print("\nFirst 5 misclassified cases:")
print(mis_df_sorted.head(5))





# # 12. confusion matrix heatmap figure
fig, ax = plt.subplots()
im = ax.imshow(cm, cmap="Blues")

ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(["Calm (0)", "Choppy (1)"])
ax.set_yticklabels(["Calm (0)", "Choppy (1)"])
ax.set_xlabel("Predicted")
ax.set_ylabel("True")
ax.set_title("Confusion Matrix: Tomorrow Choppy Prediction")

for i in range(2):
    for j in range(2):
        ax.text(j, i, cm[i, j], ha="center", va="center", color="black")

plt.tight_layout()
plt.show()


# Feature importance bar chart

fi_sorted = fi.sort_values("importance", ascending=True)
plt.figure(figsize=(6, 4))
plt.barh(fi_sorted["feature"], fi_sorted["importance"])
plt.xlabel("Importance")
plt.title("Random Forest Feature Importances")
plt.tight_layout()
plt.show()



