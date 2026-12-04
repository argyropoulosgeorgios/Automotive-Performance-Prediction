import pandas as pd

df = pd.read_csv('../data/automobiles.csv')

df['year'] = pd.to_numeric(df['name'].astype(str).str[-9:-5], errors='coerce')

filtered_ids = df.loc[df['year'] > 2000, ['id']]

filtered_ids.to_csv('filtered_ids_after_2000.csv', index=False)

print(f" {len(filtered_ids)} IDs Extracted.")
print(filtered_ids.head())