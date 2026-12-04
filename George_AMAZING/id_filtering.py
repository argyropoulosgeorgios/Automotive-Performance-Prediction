import json
from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / 'data'

# 1. Φόρτωση των IDs από το filtered_ids_after_2000.csv
ids_df = pd.read_csv(DATA_DIR / 'filtered_ids_after_2000.csv')
valid_ids = set(pd.to_numeric(ids_df['id'], errors='coerce').dropna().astype(int))

# 2. Φόρτωση του engines.csv
engines_df = pd.read_csv(DATA_DIR / 'engines.csv')

# 3. Φιλτράρισμα βάσει του 'automobile_id' (το ID που μας νοιάζει)
engines_df['automobile_id'] = pd.to_numeric(engines_df['automobile_id'], errors='coerce').astype('Int64')
filtered_engines = engines_df[engines_df['automobile_id'].isin(valid_ids)].dropna(subset=['specs']).copy()

# 4. Ασφαλές parsing του JSON
def parse_json_safe(s):
    try:
        return json.loads(s)
    except Exception:
        return None

filtered_engines['parsed'] = filtered_engines['specs'].apply(parse_json_safe)
filtered_engines = filtered_engines.dropna(subset=['parsed']).reset_index(drop=True)

# 5. Ξεδίπλωμα (flatten) όλων των specs σε στήλες
specs_expanded = pd.json_normalize(filtered_engines['parsed'])

# Ένωση ΜΟΝΟ με το 'automobile_id' και 'name' (χωρίς το id του κινητήρα)
final_df = pd.concat([
    filtered_engines[['automobile_id', 'name']],
    specs_expanded
], axis=1)

# 6. Κρατάμε ΜΟΝΟ όσα έχουν καταγεγραμμένο χρόνο 0-100 km/h
target_col = 'Performance Specs.Acceleration 0-62 Mph (0-100 Kph):'
final_df = final_df.dropna(subset=[target_col]).reset_index(drop=True)

# 7. Καθαρισμός αλλαγών γραμμής (\r, \n) ώστε να μην σπάει καμία γραμμή
for col in final_df.select_dtypes(include=['object', 'string']).columns:
    final_df[col] = final_df[col].str.replace(r'[\r\n]+', ' | ', regex=True).str.strip()

# 8. Export σε καθαρό, μονογραμμικό CSV
output_path = DATA_DIR / 'engines_clean_with_0_100.csv'
final_df.to_csv(output_path, index=False, lineterminator='\n')

print(f"Έτοιμο! {len(final_df)} γραμμές, {final_df.shape[1]} στήλες.")
print(final_df[['automobile_id', 'name', target_col]].head())