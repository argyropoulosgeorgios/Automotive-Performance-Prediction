from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import shap

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor

st.set_page_config(
    page_title="0–100 km/h Acceleration Predictor",
    page_icon="🏎️",
    layout="wide"
)

st.title("🏎️ Πρόβλεψη Επιτάχυνσης 0–100 km/h")
st.caption("Hybrid Log-Physics + XGBoost (Residual Learning) • Quantile Intervals (90%) • Live SHAP Explainability")

# ---------------------------------------------------------
# 1. Εκπαίδευση μοντέλων με cache (τρέχει ΜΙΑ φορά)
# ---------------------------------------------------------
@st.cache_resource
def load_and_train():
    data_path = Path(__file__).resolve().parent.parent / 'data' / 'ml_ready_dataset.csv'
    df = pd.read_csv(data_path)

    df['weight_to_hp'] = df['weight_kg'] / df['hp']
    df['log_weight_to_hp'] = np.log(df['weight_to_hp'])
    df['weight_to_torque'] = df['weight_kg'] / df['torque_nm']

    phys_num_features = [
        'hp', 'torque_nm', 'weight_kg', 'gears', 'is_turbo', 'displacement_cc', 'cd',
        'hp_per_ton', 'torque_per_ton', 'weight_to_hp', 'log_weight_to_hp', 'weight_to_torque'
    ]
    cat_features = ['drive_type', 'transmission_type', 'fuel']
    y = df['accel_0_100'].values

    # 1ο στάδιο: Εμπειρικός νόμος φυσικής σε log-space
    phys_lr = LinearRegression()
    phys_lr.fit(df[['log_weight_to_hp']], np.log(y))
    t_phys = np.clip(np.exp(phys_lr.predict(df[['log_weight_to_hp']])), 1.8, 25.0)
    y_residual = y - t_phys

    # Κοινός preprocessor για όλα τα XGBoost μοντέλα
    preprocessor = ColumnTransformer([
        ('num', SimpleImputer(strategy='median'), phys_num_features),
        ('cat', Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ]), cat_features)
    ])

    X_raw = df[phys_num_features + cat_features]
    X_trans = preprocessor.fit_transform(X_raw)

    ohe_names = list(
        preprocessor.named_transformers_['cat']
        .named_steps['onehot']
        .get_feature_names_out(cat_features)
    )
    feature_names = phys_num_features + ohe_names

    # Κύριο μοντέλο (Mean / Point Prediction)
    xgb_main = XGBRegressor(
        n_estimators=600,
        learning_rate=0.04,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1
    )
    xgb_main.fit(X_trans, y_residual)

    # Μοντέλα αβεβαιότητας (90% Prediction Interval: q=0.05 & q=0.95)
    xgb_low = XGBRegressor(
        objective='reg:quantileerror',
        quantile_alpha=0.05,
        n_estimators=300,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1
    )
    xgb_low.fit(X_trans, y_residual)

    xgb_high = XGBRegressor(
        objective='reg:quantileerror',
        quantile_alpha=0.95,
        n_estimators=300,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1
    )
    xgb_high.fit(X_trans, y_residual)

    # SHAP TreeExplainer πάνω στο κύριο μοντέλο
    explainer = shap.TreeExplainer(xgb_main)

    alpha_exp = float(phys_lr.coef_[0])
    fuels = sorted(df['fuel'].dropna().unique().tolist())

    return (
        df, phys_lr, preprocessor, xgb_main, xgb_low, xgb_high,
        explainer, feature_names, phys_num_features, cat_features, alpha_exp, fuels
    )


(
    df, phys_lr, preprocessor, xgb_main, xgb_low, xgb_high,
    explainer, feature_names, phys_num_features, cat_features, alpha_exp, fuels
) = load_and_train()


# ---------------------------------------------------------
# 2. Βοηθητική συνάρτηση πρόβλεψης + αβεβαιότητας + SHAP
# ---------------------------------------------------------
def predict_specs(specs, compute_shap=False):
    row = pd.DataFrame([{
        'hp': specs['hp'],
        'torque_nm': specs['torque_nm'],
        'weight_kg': specs['weight_kg'],
        'gears': specs['gears'],
        'is_turbo': specs['is_turbo'],
        'displacement_cc': specs['displacement_cc'],
        'cd': specs['cd'],
        'hp_per_ton': (specs['hp'] / specs['weight_kg']) * 1000,
        'torque_per_ton': (specs['torque_nm'] / specs['weight_kg']) * 1000,
        'weight_to_hp': specs['weight_kg'] / specs['hp'],
        'log_weight_to_hp': np.log(specs['weight_kg'] / specs['hp']),
        'weight_to_torque': specs['weight_kg'] / specs['torque_nm'],
        'drive_type': specs['drive_type'],
        'transmission_type': specs['transmission_type'],
        'fuel': specs['fuel']
    }])

    t_phys = float(np.clip(np.exp(phys_lr.predict(row[['log_weight_to_hp']]))[0], 1.8, 25.0))
    X_row = preprocessor.transform(row[phys_num_features + cat_features])

    residual = float(xgb_main.predict(X_row)[0])
    res_low = float(xgb_low.predict(X_row)[0])
    res_high = float(xgb_high.predict(X_row)[0])

    t_final = float(np.clip(t_phys + residual, 1.8, 25.0))
    t_low = float(np.clip(t_phys + min(res_low, residual), 1.8, 25.0))
    t_high = float(np.clip(t_phys + max(res_high, residual), 1.8, 25.0))

    shap_exp = None
    if compute_shap:
        shap_exp = explainer(pd.DataFrame(X_row, columns=feature_names))[0]

    return t_phys, residual, t_final, t_low, t_high, float(row['weight_to_hp'].iloc[0]), shap_exp


# Presets
presets = {
    "Custom": None,
    "VW Golf GTI Mk8": dict(hp=245, torque_nm=370, weight_kg=1463, drive_type="FWD", transmission_type="Automatic", fuel="Gasoline", gears=7, is_turbo=1, displacement_cc=1984, cd=0.28),
    "Tesla Model 3 LR": dict(hp=441, torque_nm=493, weight_kg=1844, drive_type="AWD", transmission_type="Automatic", fuel="Electric", gears=1, is_turbo=0, displacement_cc=0, cd=0.23),
    "Toyota Yaris 1.5": dict(hp=125, torque_nm=153, weight_kg=1040, drive_type="FWD", transmission_type="Manual", fuel="Gasoline", gears=6, is_turbo=0, displacement_cc=1490, cd=0.29),
    "Porsche 911 Carrera": dict(hp=385, torque_nm=450, weight_kg=1505, drive_type="RWD", transmission_type="Automatic", fuel="Gasoline", gears=8, is_turbo=1, displacement_cc=2981, cd=0.29),
}

# ---------------------------------------------------------
# 3. Tabs: Live Simulator | Head-to-Head
# ---------------------------------------------------------
tab1, tab2 = st.tabs(["🎛️ Live Simulator, SHAP & Καμπύλη Φυσικής", "⚔️ Head-to-Head Σύγκριση"])

with tab1:
    st.sidebar.header("⚙️ Χαρακτηριστικά Αυτοκινήτου")
    selected_preset = st.sidebar.selectbox("Γρήγορη επιλογή (Preset)", list(presets.keys()))
    p = presets[selected_preset] or dict(
        hp=180, torque_nm=280, weight_kg=1400, drive_type="FWD",
        transmission_type="Automatic", fuel="Gasoline", gears=6, is_turbo=1, displacement_cc=1500, cd=0.29
    )

    hp = st.sidebar.slider("Ιπποδύναμη (HP)", 40, 1000, int(p["hp"]), step=5)
    torque_nm = st.sidebar.slider("Ροπή (Nm)", 80, 1200, int(p["torque_nm"]), step=5)
    weight_kg = st.sidebar.slider("Βάρος (kg)", 600, 3000, int(p["weight_kg"]), step=10)

    drive_options = ["FWD", "RWD", "AWD"]
    trans_options = ["Automatic", "Manual", "CVT"]
    drive_type = st.sidebar.selectbox("Μετάδοση", drive_options, index=drive_options.index(p["drive_type"]))
    transmission_type = st.sidebar.selectbox("Κιβώτιο", trans_options, index=trans_options.index(p["transmission_type"]))
    fuel_idx = fuels.index(p["fuel"]) if p["fuel"] in fuels else 0
    fuel = st.sidebar.selectbox("Καύσιμο", fuels, index=fuel_idx)

    with st.sidebar.expander("Περισσότερα Specs"):
        gears = st.slider("Σχέσεις κιβωτίου", 1, 10, int(p["gears"]))
        is_turbo = 1 if st.checkbox("Turbo / Supercharged", value=bool(p["is_turbo"])) else 0
        displacement_cc = st.number_input("Κυβισμός (cc)", 0, 8000, int(p["displacement_cc"]), step=100)
        cd = st.slider("Αεροδυναμική (Cd)", 0.18, 0.55, float(p["cd"]), step=0.01)

    current_specs = dict(
        hp=hp, torque_nm=torque_nm, weight_kg=weight_kg, drive_type=drive_type,
        transmission_type=transmission_type, fuel=fuel, gears=gears, is_turbo=is_turbo,
        displacement_cc=displacement_cc, cd=cd
    )
    t_phys, residual, t_final, t_low, t_high, w_to_hp, shap_exp = predict_specs(current_specs, compute_shap=True)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("⏱️ Τελική Πρόβλεψη 0–100", f"{t_final:.2f} sec")
    col2.metric("📊 90% Εύρος Αβεβαιότητας", f"{t_low:.2f} – {t_high:.2f} s")
    col3.metric("🔬 Εκτίμηση Φυσικής (t_phys)", f"{t_phys:.2f} sec")
    col4.metric("🤖 Διόρθωση XGBoost", f"{residual:+.2f} sec", delta=f"{residual:+.2f} sec", delta_color="inverse")

    g_left, g_right = st.columns(2)

    with g_left:
        st.subheader("📈 Θέση στον Νόμο της Φυσικής")
        fig1, ax = plt.subplots(figsize=(7, 4.5))
        sample = df.sample(min(2000, len(df)), random_state=42)
        ax.scatter(sample['weight_to_hp'], sample['accel_0_100'], alpha=0.18, s=12, color='#6c757d', label='Dataset')

        x_grid = np.linspace(2.0, 22.0, 200)
        y_curve = np.clip(np.exp(phys_lr.predict(pd.DataFrame({'log_weight_to_hp': np.log(x_grid)}))), 1.8, 25.0)
        ax.plot(x_grid, y_curve, color='#1f77b4', linewidth=2.5, label=f't ∝ (m/P)^{alpha_exp:.3f}')

        ax.scatter([w_to_hp], [t_phys], color='#ff7f0e', s=100, zorder=5, edgecolor='black', label=f'Φυσική ({t_phys:.2f}s)')
        ax.scatter([w_to_hp], [t_final], color='#d62728', s=130, zorder=6, marker='*', edgecolor='black', label=f'Τελική ({t_final:.2f}s)')

        ax.set_xlim(1.5, 22.5)
        ax.set_ylim(1.5, 20.5)
        ax.set_xlabel('Βάρος / Ισχύς (kg / HP)')
        ax.set_ylabel('0–100 km/h (sec)')
        ax.grid(True, alpha=0.25)
        ax.legend(loc='upper left', fontsize=8)
        st.pyplot(fig1)
        plt.close(fig1)

    with g_right:
        st.subheader("🔍 Γιατί έκανε αυτή τη διόρθωση (SHAP)")
        fig2 = plt.figure(figsize=(7, 4.5))
        shap.plots.waterfall(shap_exp, max_display=8, show=False)
        plt.title("Συνεισφορά κάθε feature στο Residual (sec)")
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)

with tab2:
    st.subheader("Σύγκριση 2 Αυτοκινήτων (Α vs Β)")
    preset_names = [k for k in presets.keys() if k != "Custom"]

    c_left, c_right = st.columns(2)
    with c_left:
        name_a = st.selectbox("Αυτοκίνητο Α", preset_names, index=0)
        specs_a = presets[name_a]
        ta_p, ta_r, ta_f, ta_lo, ta_hi, wa, _ = predict_specs(specs_a)
        st.metric(f"{name_a}", f"{ta_f:.2f} sec")
        st.write(f"• **90% Εύρος:** {ta_lo:.2f} – {ta_hi:.2f} sec")
        st.write(f"• **Φυσική:** {ta_p:.2f}s | **XGBoost Residual:** {ta_r:+.2f}s")
        st.write(f"• **{specs_a['hp']} HP** | **{specs_a['weight_kg']} kg** | **{specs_a['drive_type']}** | **{specs_a['fuel']}**")

    with c_right:
        name_b = st.selectbox("Αυτοκίνητο Β", preset_names, index=1)
        specs_b = presets[name_b]
        tb_p, tb_r, tb_f, tb_lo, tb_hi, wb, _ = predict_specs(specs_b)
        diff = tb_f - ta_f
        st.metric(f"{name_b}", f"{tb_f:.2f} sec", delta=f"{diff:+.2f}s vs A", delta_color="inverse")
        st.write(f"• **90% Εύρος:** {tb_lo:.2f} – {tb_hi:.2f} sec")
        st.write(f"• **Φυσική:** {tb_p:.2f}s | **XGBoost Residual:** {tb_r:+.2f}s")
        st.write(f"• **{specs_b['hp']} HP** | **{specs_b['weight_kg']} kg** | **{specs_b['drive_type']}** | **{specs_b['fuel']}**")

    winner = name_a if ta_f < tb_f else (name_b if tb_f < ta_f else "Ισοπαλία")
    if winner != "Ισοπαλία":
        st.success(f"🏆 Νικητής στο 0–100 km/h: **{winner}** (κατά **{abs(ta_f - tb_f):.2f} sec**)")
    else:
        st.info("🤝 Ακριβώς ίδια πρόβλεψη!")

#run streamlit run George_AMAZING/demo.py