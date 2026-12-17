from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / 'data'
df = pd.read_csv(DATA_DIR / 'engines_clean_with_0_100.csv')

clean = pd.DataFrame()
clean['automobile_id'] = df['automobile_id']
clean['name'] = df['name']

# 1. Target: Επιτάχυνση 0-100 km/h (seconds)
target_col = 'Performance Specs.Acceleration 0-62 Mph (0-100 Kph):'
clean['accel_0_100'] = pd.to_numeric(
    df[target_col].astype(str).str.extract(r'(\d+\.?\d*)', expand=False), errors='coerce'
)

# 2. Power (HP) — fallback στο Total Maximum Power αν λείπει το απλό Power (υβριδικά/EV)
hp_main = pd.to_numeric(df['Engine Specs.Power:'].astype(str).str.extract(r'(\d+\.?\d*)\s*Hp', expand=False), errors='coerce')
hp_total = pd.to_numeric(df.get('Engine Specs.Total Maximum Power:', pd.Series(dtype=str)).astype(str).str.extract(r'(\d+\.?\d*)\s*Hp', expand=False), errors='coerce')
clean['hp'] = hp_main.fillna(hp_total)

# 3. Torque (Nm) — fallback στο Total Maximum Torque
tq_main = pd.to_numeric(df['Engine Specs.Torque:'].astype(str).str.extract(r'(\d+\.?\d*)\s*Nm', expand=False), errors='coerce')
tq_total = pd.to_numeric(df.get('Engine Specs.Total Maximum Torque:', pd.Series(dtype=str)).astype(str).str.extract(r'(\d+\.?\d*)\s*Nm', expand=False), errors='coerce')
clean['torque_nm'] = tq_main.fillna(tq_total)

# 4. Weight (Kg)
clean['weight_kg'] = pd.to_numeric(
    df['Weight Specs.Unladen Weight:'].astype(str).str.extract(r'\((\d+\.?\d*)\s*Kg\)', expand=False), errors='coerce'
)

# 5. Displacement (Cm3) & Aerodynamics (Cd)
clean['displacement_cc'] = pd.to_numeric(
    df['Engine Specs.Displacement:'].astype(str).str.extract(r'(\d+\.?\d*)\s*Cm3', expand=False), errors='coerce'
)
clean['cd'] = pd.to_numeric(df.get('Dimensions.Aerodynamics (Cd):'), errors='coerce')

# 6. Drive Type (FWD / RWD / AWD)
def clean_drive(val):
    s = str(val).lower()
    if 'all' in s or '4x4' in s or 'awd' in s:
        return 'AWD'
    if 'rear' in s:
        return 'RWD'
    if 'front' in s:
        return 'FWD'
    return np.nan

clean['drive_type'] = df['Transmission Specs.Drive Type:'].apply(clean_drive)

# 7. Gearbox (Αριθμός σχέσεων & Τύπος)
gb_str = df['Transmission Specs.Gearbox:'].astype(str)
clean['gears'] = pd.to_numeric(gb_str.str.extract(r'(\d+)-Speed', expand=False), errors='coerce')

def clean_trans_type(val):
    s = str(val).lower()
    if 'cvt' in s:
        return 'CVT'
    if 'manual' in s:
        return 'Manual'
    if 'automatic' in s or 'dct' in s or 'dsg' in s or 's tronic' in s:
        return 'Automatic'
    return np.nan

clean['transmission_type'] = gb_str.apply(clean_trans_type)

# 8. Forced Induction (Turbo / Supercharged = 1, αλλιώς 0) & Fuel
fs_str = df['Engine Specs.Fuel System:'].astype(str).str.lower()
clean['is_turbo'] = np.where(fs_str.str.contains('turbo|supercharg|kompressor'), 1, 0)
clean['fuel'] = df['Engine Specs.Fuel:']

# 9. Derived Physics Features (HP/ton & Nm/ton)
clean['hp_per_ton'] = (clean['hp'] / clean['weight_kg']) * 1000
clean['torque_per_ton'] = (clean['torque_nm'] / clean['weight_kg']) * 1000

# 10. Καθαρισμός: αφαίρεση κενών στα βασικά πεδία, outliers & ακριβών διπλοτύπων
clean = clean.dropna(subset=['accel_0_100', 'hp', 'weight_kg'])
clean = clean[
    (clean['accel_0_100'] >= 1.8) & (clean['accel_0_100'] <= 25.0) &
    (clean['weight_kg'] >= 500) & (clean['weight_kg'] <= 3500) &
    (clean['hp'] >= 30)
]

feature_cols = [
    'hp', 'torque_nm', 'weight_kg', 'drive_type', 'transmission_type',
    'gears', 'is_turbo', 'fuel', 'displacement_cc', 'cd',
    'hp_per_ton', 'torque_per_ton'
]
clean = clean.drop_duplicates(subset=feature_cols + ['accel_0_100']).reset_index(drop=True)

# 11. Αποθήκευση τελικού CSV
output_path = DATA_DIR / 'ml_ready_dataset.csv'
clean.to_csv(output_path, index=False, lineterminator='\n')

print(f"Έτοιμο τελικό dataset: {clean.shape[0]} γραμμές, {clean.shape[1]} στήλες -> {output_path}")
print("\nΠοσοστό πληρότητας ανά στήλη (%):")
print((clean.notna().mean() * 100).round(1))
print("\nΠρώτες 5 γραμμές:")
print(clean.head())