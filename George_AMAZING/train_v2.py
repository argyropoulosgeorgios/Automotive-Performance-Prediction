from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, KFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

# ---------------------------------------------------------
# 1. Φόρτωση του καθαρού dataset
# ---------------------------------------------------------
DATA_DIR = Path(__file__).resolve().parent.parent / 'data'
df = pd.read_csv(DATA_DIR / 'ml_ready_dataset.csv')

# ---------------------------------------------------------
# 2. Physics-informed Features (Power + Torque + Log-space)
#    t = c * (m / P)^a  =>  log(t) = log(c) + a * log(m / P)
# ---------------------------------------------------------
df['weight_to_hp'] = df['weight_kg'] / df['hp']
df['log_weight_to_hp'] = np.log(df['weight_to_hp'])
df['weight_to_torque'] = df['weight_kg'] / df['torque_nm']

raw_num_features = ['hp', 'torque_nm', 'weight_kg', 'gears', 'is_turbo', 'displacement_cc', 'cd']
phys_num_features = raw_num_features + [
    'hp_per_ton', 'torque_per_ton', 'weight_to_hp', 'log_weight_to_hp', 'weight_to_torque'
]
cat_features = ['drive_type', 'transmission_type', 'fuel']
target = 'accel_0_100'


# ---------------------------------------------------------
# 3. Preprocessor Helper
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
# 4. Train / Test split (80% / 20%)
# ---------------------------------------------------------
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
y_train = train_df[target].values
y_test = test_df[target].values

# Φυσικός νόμος σε Log-space: log(t_phys) = a * log(m/P) + b
phys_lr = LinearRegression()
phys_lr.fit(train_df[['log_weight_to_hp']], np.log(y_train))
alpha_exp = phys_lr.coef_[0]
print(f"\nΕκτιμώμενος εκθέτης φυσικής (alpha) στο t = c * (m/P)^alpha: {alpha_exp:.3f}")

log_t_phys_train = phys_lr.predict(train_df[['log_weight_to_hp']])
log_t_phys_test = phys_lr.predict(test_df[['log_weight_to_hp']])
t_phys_train = np.clip(np.exp(log_t_phys_train), 1.8, 25.0)
t_phys_test = np.clip(np.exp(log_t_phys_test), 1.8, 25.0)

# Residual σε γραμμικό χρόνο (y - t_phys)
y_train_residual = y_train - t_phys_train

# ---------------------------------------------------------
# 5. Αξιολόγηση & Σύγκριση Μοντέλων
# ---------------------------------------------------------
results = []


def evaluate(name, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = root_mean_squared_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    results.append({
        'Model': name,
        'MAE (sec)': round(mae, 3),
        'RMSE (sec)': round(rmse, 3),
        'R²': round(r2, 4)
    })


# 1. Linear Regression (Raw specs)
m1 = Pipeline([
    ('prep', make_preprocessor(raw_num_features, cat_features, scale=True)),
    ('model', LinearRegression())
])
m1.fit(train_df[raw_num_features + cat_features], y_train)
evaluate('1. Linear Regression (Raw specs)', y_test, m1.predict(test_df[raw_num_features + cat_features]))

# 2. Linear Regression (+ Physics, direct target)
m2 = Pipeline([
    ('prep', make_preprocessor(phys_num_features, cat_features, scale=True)),
    ('model', LinearRegression())
])
m2.fit(train_df[phys_num_features + cat_features], y_train)
evaluate('2. Linear Regression (+ Physics)', y_test, m2.predict(test_df[phys_num_features + cat_features]))

# 3. Linear Regression (+ Physics, Log-target)
m3 = Pipeline([
    ('prep', make_preprocessor(phys_num_features, cat_features, scale=True)),
    ('model', LinearRegression())
])
m3.fit(train_df[phys_num_features + cat_features], np.log(y_train))
pred_m3 = np.clip(np.exp(m3.predict(test_df[phys_num_features + cat_features])), 1.8, 25.0)
evaluate('3. Linear Regression (Log-Physics)', y_test, pred_m3)

# 4. kNN Regressor (k=7)
m4 = Pipeline([
    ('prep', make_preprocessor(phys_num_features, cat_features, scale=True)),
    ('model', KNeighborsRegressor(n_neighbors=7))
])
m4.fit(train_df[phys_num_features + cat_features], y_train)
evaluate('4. kNN Regressor (k=7)', y_test, m4.predict(test_df[phys_num_features + cat_features]))

# 5. Random Forest (200 trees)
m5 = Pipeline([
    ('prep', make_preprocessor(phys_num_features, cat_features, scale=False)),
    ('model', RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1))
])
m5.fit(train_df[phys_num_features + cat_features], y_train)
evaluate('5. Random Forest (200 trees)', y_test, m5.predict(test_df[phys_num_features + cat_features]))

# 6. Hybrid Log-Physics + XGBoost (Residual Learning)
xgb_pipeline = Pipeline([
    ('prep', make_preprocessor(phys_num_features, cat_features, scale=False)),
    ('model', XGBRegressor(
        n_estimators=600,
        learning_rate=0.04,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1
    ))
])
xgb_pipeline.fit(train_df[phys_num_features + cat_features], y_train_residual)
pred_m6 = np.clip(t_phys_test + xgb_pipeline.predict(test_df[phys_num_features + cat_features]), 1.8, 25.0)
evaluate('6. Hybrid Log-Physics + XGBoost', y_test, pred_m6)

print("\n=== ΣΥΓΚΡΙΣΗ ΜΟΝΤΕΛΩΝ (0-100 km/h) ===")
print(pd.DataFrame(results).to_string(index=False))

# ---------------------------------------------------------
# 6. 5-Fold Cross-Validation για το Hybrid Log-Physics + XGBoost
# ---------------------------------------------------------
kf = KFold(n_splits=5, shuffle=True, random_state=42)
cv_mae, cv_rmse, cv_r2 = [], [], []

for tr_idx, val_idx in kf.split(df):
    tr, val = df.iloc[tr_idx], df.iloc[val_idx]

    # Fit physics inside each fold (no data leakage!)
    pl = LinearRegression()
    pl.fit(tr[['log_weight_to_hp']], np.log(tr[target].values))
    t_tr = np.clip(np.exp(pl.predict(tr[['log_weight_to_hp']])), 1.8, 25.0)
    t_val = np.clip(np.exp(pl.predict(val[['log_weight_to_hp']])), 1.8, 25.0)

    model_cv = Pipeline([
        ('prep', make_preprocessor(phys_num_features, cat_features, scale=False)),
        ('model', XGBRegressor(
            n_estimators=600, learning_rate=0.04, max_depth=6,
            subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0,
            random_state=42, n_jobs=-1
        ))
    ])
    model_cv.fit(tr[phys_num_features + cat_features], tr[target].values - t_tr)
    p_val = np.clip(t_val + model_cv.predict(val[phys_num_features + cat_features]), 1.8, 25.0)

    cv_mae.append(mean_absolute_error(val[target].values, p_val))
    cv_rmse.append(root_mean_squared_error(val[target].values, p_val))
    cv_r2.append(r2_score(val[target].values, p_val))

print("\n=== 5-FOLD CROSS-VALIDATION (Hybrid Log-Physics + XGBoost) ===")
print(f"MAE : {np.mean(cv_mae):.3f} ± {np.std(cv_mae):.3f} sec")
print(f"RMSE: {np.mean(cv_rmse):.3f} ± {np.std(cv_rmse):.3f} sec")
print(f"R²  : {np.mean(cv_r2):.4f} ± {np.std(cv_r2):.4f}")

# ---------------------------------------------------------
# 7. Error Analysis ανά Καύσιμο & Μετάδοση (Test Set)
# ---------------------------------------------------------
eval_df = test_df[['name', 'fuel', 'drive_type', 'hp', 'weight_kg', target]].copy()
eval_df['pred'] = pred_m6
eval_df['abs_err'] = np.abs(eval_df[target] - eval_df['pred'])

print("\n=== ERROR ANALYSIS ΑΝΑ ΚΑΥΣΙΜΟ (MAE σε sec) ===")
fuel_stats = eval_df.groupby('fuel')['abs_err'].agg(['count', 'mean']).sort_values('count', ascending=False)
print(fuel_stats.rename(columns={'mean': 'MAE (sec)'}).round(3).to_string())

print("\n=== ERROR ANALYSIS ΑΝΑ ΜΕΤΑΔΟΣΗ (MAE σε sec) ===")
drive_stats = eval_df.groupby('drive_type')['abs_err'].agg(['count', 'mean']).sort_values('count', ascending=False)
print(drive_stats.rename(columns={'mean': 'MAE (sec)'}).round(3).to_string())

print("\n=== TOP 10 ΧΕΙΡΟΤΕΡΕΣ ΠΡΟΒΛΕΨΕΙΣ ===")
top10 = eval_df.nlargest(10, 'abs_err')[['name', 'hp', 'weight_kg', target, 'pred', 'abs_err']]
print(top10.round(2).to_string(index=False))