# Module_6_INST414
# Predicting Tomorrow's Wave Conditions at the Mouth of the Patapsco River

This repository contains a small supervised learning project that uses Chesapeake Bay buoy data to predict whether **tomorrow at noon** will have **calm** or **choppy** wave conditions at the mouth of the Patapsco River.

The project is designed as a compact example of:

- Cleaning and transforming real environmental time series into a supervised dataset  
- Framing a binary classification problem from continuous measurements  
- Training and evaluating a Random Forest classifier in scikit-learn  
- Inspecting feature importance and misclassified samples  

The work was completed for a course assignment in supervised learning.

---

## Repository contents

- `SN_OCEAN_2020-2025_noon.csv`  
  Daily noon measurements from a Chesapeake Bay buoy near the Patapsco River mouth (2020–2025 subset). Each row corresponds to one day at approximately 12:00 UTC.

- `module_6_inst414.py`  
  Main analysis script. Loads the CSV, constructs labels and features, trains a RandomForest classifier, prints metrics, and produces plots of the confusion matrix and feature importances.

- `README.md`  
  Project description and usage instructions.

---

## Data description

The file `SN_OCEAN_2020-2025_noon.csv` is a trimmed version of buoy data, already filtered to one record per day around noon. For each day it includes at least the following variables:

- `Time (UTC)` – timestamp of the observation  
- `Temperature` – water temperature (°C)  
- `Salinity` – practical salinity units (PSU)  
- `Significant wave height` – meters  
- `Wave period` – seconds  
- `Wave from direction` – degrees clockwise from north  
- `North surface currents` – near surface current component (north)  
- `East surface currents` – near surface current component (east)  

The script parses the timestamp into a `datetime` column and adds:

- `month` (1–12)  
- `day_of_year` (1–366)  
- `wave_dir_sin`, `wave_dir_cos` (sine and cosine of the direction angle)  

---

## Problem formulation

The prediction task is:

> Given **today’s** noon measurements at the buoy, will **tomorrow’s** noon significant wave height be “calm” or “choppy”?

The label is constructed from tomorrow’s noon significant wave height \(H_{\text{tomorrow}}\) using a 0.3 meter threshold:

- `tomorrow_is_choppy = 1` if \(H_{\text{tomorrow}} \ge 0.3\) m  
- `tomorrow_is_choppy = 0` otherwise  

To create this label, the script:

1. Sorts rows by `datetime`.  
2. Marks whether each day is choppy (`is_choppy_today`) based on its own wave height.  
3. Shifts this indicator by one day to obtain `tomorrow_is_choppy`.  
4. Drops the last row, which has no “tomorrow” label.

This produces a supervised dataset of 391 daily examples, with class imbalance (more calm than choppy tomorrows).

---

## Features and model

The model uses only **today’s** noon measurements as features. The feature set is:

- `Temperature`  
- `Salinity`  
- `Significant wave height` (today)  
- `Wave period`  
- `wave_dir_sin`  
- `wave_dir_cos`  
- `North surface currents`  
- `East surface currents`  
- `month`  
- `day_of_year`  

The classifier is a `RandomForestClassifier` from scikit-learn with:

- 200 trees (`n_estimators=200`)  
- `class_weight="balanced"` to partially offset class imbalance  
- A fixed `random_state` for reproducibility  

The dataset is split into training and test sets with an 80/20 split and stratification on the label:

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
