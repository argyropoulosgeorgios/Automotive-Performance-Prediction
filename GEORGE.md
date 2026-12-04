# Ημερολόγιο Προόδου – Automotive 0–100 km/h Prediction

## Τι κάναμε
* **Καθαρισμός Δεδομένων (`engines_clean_with_0_100.csv`):** Κρατήσαμε μόνο τα μοντέλα με έγκυρο `0–100 km/h` και το `automobile_id` (ID μοντέλου), καθαρίζοντας τις αλλαγές γραμμής (`\r`, `\n`) ώστε να αντιστοιχεί αυστηρά **1 αυτοκίνητο ανά γραμμή**.
* **Feature Selection & Engineering (`data/ml_ready_dataset.csv`):** Δημιουργήσαμε το τελικό dataset με **16.042 εγγραφές** και **13 βασικές μεταβλητές**:
  * **Target:** `accel_0_100`
  * **Inputs:** `hp`, `torque_nm`, `weight_kg`, `drive_type`, `transmission_type`, `gears`, `is_turbo`, `fuel`, `displacement_cc`, `cd`
  * **Engineered:** `hp_per_ton`, `torque_per_ton`
  * **Metadata (εκτός εκπαίδευσης):** `automobile_id`, `name`
* **Οργάνωση Repo & GitHub:**
  * Κοινός φάκελος `data/` για το `ml_ready_dataset.csv`.
  * Προσωπικός φάκελος `giorgos/` για τα scripts (ορατός σε όλους, αλλά ο καθένας επεξεργάζεται μόνο τον δικό του φάκελο για μηδενικά merge conflicts).
  * Έγινε commit & push στο κοινό GitHub repository.

## Επόμενα Βήματα
1. [ ] Εκτέλεση `giorgos/train.py` (`Ridge`, `Random Forest`, `LightGBM`, `XGBoost`) με `GroupShuffleSplit` ανά `automobile_id`.
2. [ ] Έλεγχος μετρικών (`MAE`, `RMSE`, $R^2$) και `Error Analysis`.
3. [ ] Δημιουργία `giorgos/predict.py` για custom input προβλέψεις.