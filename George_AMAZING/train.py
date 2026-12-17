from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

# ---------------------------------------------------------
# 1. Φόρτωση του καθαρού dataset
# ---------------------------------------------------------
DATA_DIR = Path(__file__).resolve().parent.parent / 'data'
df = pd.read_csv(DATA_DIR / 'ml_ready_dataset.csv')

# ---------------------------------------------------------
# 2. Physics-informed Feature (t_physics ∝ weight / hp)
#    Η σχέση m / P προκύπτει από την κινητική ενέργεια:
#    P * t ≈ 1/2 * m * v^2  =>  t ∝ m / P
# ---------------------------------------------------------
df['weight_to_hp'] = df['weight_kg'] / df['hp']

# Diagnostic: δες τα 5 πιο ακραία outliers στο weight_to_hp
print("\nTop 5 outliers στο weight_to_hp:")
print(df.nlargest(5, 'weight_to_hp')[['name', 'hp', 'weight_kg', 'accel_0_100', 'weight_to_hp']])

# ---------------------------------------------------------
# 3. Ορισμός features & Train / Test split (80% / 20%)
# ---------------------------------------------------------
raw_num_features = ['hp', 'torque_nm', 'weight_kg', 'gears', 'is_turbo', 'displacement_cc', 'cd']
phys_num_features = raw_num_features + ['hp_per_ton', 'torque_per_ton', 'weight_to_hp']
cat_features = ['drive_type', 'transmission_type', 'fuel']

target = 'accel_0_100'

train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
y_train = train_df[target].values
y_test = test_df[target].values

# Υπολογισμός απλής σταθεράς φυσικής: t_physics = a * (weight / hp) + b
# (Fit ΜΟΝΟ στο train_df για να μην έχουμε leakage + clipping σε λογικά όρια!)
phys_lr = LinearRegression()
phys_lr.fit(train_df[['weight_to_hp']], y_train)
t_phys_train = np.clip(phys_lr.predict(train_df[['weight_to_hp']]), 1.8, 25.0)
t_phys_test = np.clip(phys_lr.predict(test_df[['weight_to_hp']]), 1.8, 25.0)

# Residuals (αυτό που θα μάθει να διορθώνει το Hybrid XGBoost!)
y_train_residual = y_train - t_phys_train

# ---------------------------------------------------------
# 4. Preprocessors
# ---------------------------------------------------------
def make_preprocessor(num_cols, cat_cols, scale=True):
    num_steps = [('imputer', SimpleImputer(strategy='median'))]
    if scale:
        num_steps.append(('scaler', StandardScaler()))
    cat_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])
    return ColumnTransformer([
        ('num', Pipeline(num_steps), num_cols),
        ('cat', cat_pipe, cat_cols)
    ])

# ---------------------------------------------------------
# 5. Βοηθητική συνάρτηση αξιολόγησης
# ---------------------------------------------------------
results = []

def evaluate(name, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = root_mean_squared_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    results.append({'Model': name, 'MAE (sec)': round(mae, 3), 'RMSE (sec)': round(rmse, 3), 'R²': round(r2, 4)})

# ---------------------------------------------------------
# 6. Εκπαίδευση & Σύγκριση Μοντέλων (από την ύλη -> Hybrid)
# ---------------------------------------------------------

# Μοντέλο 1: Linear Regression (ωμά specs)
m1 = Pipeline([
    ('prep', make_preprocessor(raw_num_features, cat_features, scale=True)),
    ('model', LinearRegression())
])
m1.fit(train_df[raw_num_features + cat_features], y_train)
evaluate('1. Linear Regression (Raw specs)', y_test, m1.predict(test_df[raw_num_features + cat_features]))

# Μοντέλο 2: Linear Regression + Physics Features
m2 = Pipeline([
    ('prep', make_preprocessor(phys_num_features, cat_features, scale=True)),
    ('model', LinearRegression())
])
m2.fit(train_df[phys_num_features + cat_features], y_train)
evaluate('2. Linear Regression (+ Physics)', y_test, m2.predict(test_df[phys_num_features + cat_features]))

# Μοντέλο 3: kNN Regressor (k=7, scaled)
m3 = Pipeline([
    ('prep', make_preprocessor(phys_num_features, cat_features, scale=True)),
    ('model', KNeighborsRegressor(n_neighbors=7))
])
m3.fit(train_df[phys_num_features + cat_features], y_train)
evaluate('3. kNN Regressor (k=7)', y_test, m3.predict(test_df[phys_num_features + cat_features]))

# Μοντέλο 4: Decision Tree Regressor
m4 = Pipeline([
    ('prep', make_preprocessor(phys_num_features, cat_features, scale=False)),
    ('model', DecisionTreeRegressor(max_depth=12, random_state=42))
])
m4.fit(train_df[phys_num_features + cat_features], y_train)
evaluate('4. Decision Tree', y_test, m4.predict(test_df[phys_num_features + cat_features]))

# Μοντέλο 5: Random Forest Regressor (Bagging Ensemble)
m5 = Pipeline([
    ('prep', make_preprocessor(phys_num_features, cat_features, scale=False)),
    ('model', RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1))
])
m5.fit(train_df[phys_num_features + cat_features], y_train)
evaluate('5. Random Forest (200 trees)', y_test, m5.predict(test_df[phys_num_features + cat_features]))

# Μοντέλο 6: Hybrid Physics + XGBoost (Residual Learning)
m6 = Pipeline([
    ('prep', make_preprocessor(phys_num_features, cat_features, scale=False)),
    ('model', XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1
    ))
])
m6.fit(train_df[phys_num_features + cat_features], y_train_residual)
pred_m6 = t_phys_test + m6.predict(test_df[phys_num_features + cat_features])
evaluate('6. Hybrid Physics + XGBoost', y_test, pred_m6)

# ---------------------------------------------------------
# 7. Εκτύπωση τελικού πίνακα αποτελεσμάτων
# ---------------------------------------------------------
results_df = pd.DataFrame(results)
print("\n=== ΣΥΓΚΡΙΣΗ ΜΟΝΤΕΛΩΝ (0-100 km/h) ===")
print(results_df.to_string(index=False))