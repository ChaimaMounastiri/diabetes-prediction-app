import streamlit as st
import pandas as pd
import numpy as np
import joblib
import difflib

# ------------------------------------------------------------------
# Configuration de la page
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Prédiction Diabète & Chatbot",
    page_icon="🩺",
    layout="centered",
)

# ------------------------------------------------------------------
# Style (CSS)
# ------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Poppins', sans-serif; }

    /* Fond de l'application */
    .stApp {
        background: linear-gradient(160deg, #f0f9f4 0%, #e8f1fb 100%);
    }
    .block-container { padding-top: 2rem; max-width: 820px; }

    /* En-tête */
    .hero {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        padding: 2.2rem 1.5rem;
        border-radius: 22px;
        text-align: center;
        color: white;
        box-shadow: 0 12px 30px rgba(17, 153, 142, 0.25);
        margin-bottom: 1.5rem;
    }
    .hero h1 { margin: 0; font-size: 2rem; font-weight: 700; color: white; }
    .hero p  { margin: .6rem 0 0 0; font-size: 1rem; opacity: .95; }

    /* Titres de section */
    .section-title {
        display: flex; align-items: center; gap: .6rem;
        font-size: 1.25rem; font-weight: 600; color: #0b5d54;
        margin: .5rem 0 .8rem 0;
    }
    .section-title::after {
        content: ""; flex: 1; height: 2px;
        background: linear-gradient(90deg, #11998e55, transparent);
    }

    /* Onglets */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px; background: white; padding: 6px;
        border-radius: 14px; box-shadow: 0 4px 14px rgba(0,0,0,.06);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px; padding: 10px 22px; font-weight: 500;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #11998e, #38ef7d);
        color: white !important;
    }
    .stTabs [data-baseweb="tab-highlight"],
    .stTabs [data-baseweb="tab-border"] { display: none; }

    /* Champs */
    .stNumberInput label, .stSelectbox label, .stTextInput label {
        font-weight: 500; color: #25405a;
    }
    .stNumberInput input, .stTextInput input {
        border-radius: 10px;
    }

    /* Boutons */
    .stButton > button {
        width: 100%;
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        color: white; border: none; border-radius: 14px;
        padding: .8rem 1rem; font-size: 1.05rem; font-weight: 600;
        box-shadow: 0 8px 20px rgba(17, 153, 142, 0.3);
        transition: transform .15s ease, box-shadow .15s ease;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 12px 26px rgba(17, 153, 142, 0.4);
        color: white; border: none;
    }

    /* Cartes de résultat */
    .result-card {
        border-radius: 20px; padding: 1.6rem; text-align: center;
        margin-top: 1rem; box-shadow: 0 10px 26px rgba(0,0,0,.08);
    }
    .result-card .icon  { font-size: 3rem; }
    .result-card .title { font-size: 1.4rem; font-weight: 700; margin: .3rem 0; }
    .result-card .text  { font-size: 1rem; }
    .result-bad  { background: linear-gradient(135deg, #fff1f0, #ffd9d6); color: #a8071a; border: 1px solid #ffb3ad; }
    .result-good { background: linear-gradient(135deg, #effff4, #d2f7de); color: #0b6b33; border: 1px solid #a5e8bd; }

    /* Bulles de chat */
    .bubble-user, .bubble-bot {
        padding: .9rem 1.2rem; border-radius: 18px; margin: .5rem 0;
        max-width: 85%; line-height: 1.5;
    }
    .bubble-user {
        background: #e3f2fd; color: #0d3c61; margin-left: auto;
        border-bottom-right-radius: 4px;
    }
    .bubble-bot {
        background: white; color: #1f3b4d; border-bottom-left-radius: 4px;
        box-shadow: 0 4px 14px rgba(0,0,0,.07); border-left: 4px solid #11998e;
    }
    .bubble-warn { border-left-color: #f5a623; }

    /* Pied de page */
    .footer {
        text-align: center; color: #6b7c8a; font-size: .8rem;
        margin-top: 2.5rem; padding-top: 1rem;
        border-top: 1px solid #d5e2ea;
    }

    /* Masquer le menu Streamlit */
    #MainMenu, footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# Charger le modèle et le scaler
# ------------------------------------------------------------------
model = joblib.load("diabetes_model.pkl")
scaler = joblib.load("scaler.pkl")

# ------------------------------------------------------------------
# En-tête
# ------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <h1>🩺 Prédiction du Diabète & Chatbot Médical</h1>
        <p>Remplissez le formulaire pour obtenir une prédiction ou posez une question sur le diabète.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_pred, tab_chat = st.tabs(["🔍 Prédiction", "💬 Chatbot"])

# ------------------------------------------------------------------
# Onglet 1 : Prédiction
# ------------------------------------------------------------------
with tab_pred:
    st.markdown('<div class="section-title">📝 Informations personnelles</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2, gap="large")

    with col1:
        pregnancies = st.number_input("🤰 Nombre de grossesses", min_value=0, max_value=20, value=1)
        glucose = st.number_input("🩸 Taux de glucose", min_value=0, max_value=200, value=100)
        blood_pressure = st.number_input("❤️ Pression artérielle", min_value=0, max_value=150, value=80)
        skin_thickness = st.number_input("📏 Épaisseur du pli cutané", min_value=0, max_value=100, value=20)

    with col2:
        insulin = st.number_input("💉 Niveau d'insuline", min_value=0, max_value=300, value=80)
        bmi = st.number_input("⚖️ Indice de masse corporelle (BMI)", min_value=0.0, max_value=50.0, value=25.0)
        dpf = st.number_input("🧬 Antécédents familiaux (DPF)", min_value=0.0, max_value=2.5, value=0.5)
        age = st.number_input("🎂 Âge", min_value=0, max_value=100, value=30)

    smoking_history = st.selectbox(
        "🚬 Historique de tabagisme",
        ("No Info", "never", "current", "former", "ever", "not current"),
    )

    st.write("")

    if st.button("🔍 Prédire le Risque de Diabète"):
        # Encodage simple
        smoking_encoded = 1 if smoking_history in ["current", "former", "ever"] else 0

        # Préparation des données
        user_data = np.array([[pregnancies, glucose, blood_pressure, skin_thickness,
                               insulin, bmi, dpf, age, smoking_encoded]])
        user_data_scaled = scaler.transform(user_data)

        # Prédiction
        prediction = model.predict(user_data_scaled)

        st.markdown('<div class="section-title">🎯 Résultat de la prédiction</div>', unsafe_allow_html=True)

        if prediction[0] == 1:
            st.markdown(
                """
                <div class="result-card result-bad">
                    <div class="icon">⚠️</div>
                    <div class="title">Diabète détecté</div>
                    <div class="text">Veuillez consulter un médecin dès que possible.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="result-card result-good">
                    <div class="icon">✅</div>
                    <div class="title">Aucun signe de diabète</div>
                    <div class="text">Continuez à prendre soin de votre santé !</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

# ------------------------------------------------------------------
# Onglet 2 : Chatbot
# ------------------------------------------------------------------
with tab_chat:
    st.markdown('<div class="section-title">💬 Chatbot d\'information médicale</div>', unsafe_allow_html=True)

    # Base de réponses
    responses = {
        "qu'est-ce que le diabète": "Le diabète est une maladie qui empêche le corps de réguler le taux de sucre dans le sang.",
        "symptômes du diabète": "Les symptômes incluent la soif excessive, la fatigue, la perte de poids et des infections fréquentes.",
        "prévention du diabète": "Adoptez une alimentation équilibrée, faites de l'exercice régulièrement et surveillez votre poids.",
        "facteurs de risque du diabète": "Les principaux facteurs sont l'hérédité, le surpoids, la sédentarité et l'âge.",
    }

    st.caption("Exemples : « Qu'est-ce que le diabète », « Symptômes du diabète », « Prévention du diabète »")

    user_question = st.text_input("Posez votre question ici...", placeholder="Ex. : symptômes du diabète")

    # Réponse automatique
    if user_question:
        user_question_lower = user_question.lower()
        best_match = difflib.get_close_matches(user_question_lower, responses.keys(), n=1, cutoff=0.5)

        st.markdown(f'<div class="bubble-user">🧑 {user_question}</div>', unsafe_allow_html=True)

        if best_match:
            response = responses[best_match[0]]
            st.markdown(f'<div class="bubble-bot">🤖 {response}</div>', unsafe_allow_html=True)
        else:
            st.markdown(
                '<div class="bubble-bot bubble-warn">🤖 Je ne comprends pas bien votre question. '
                'Pouvez-vous reformuler ?</div>',
                unsafe_allow_html=True,
            )

# ------------------------------------------------------------------
# Pied de page
# ------------------------------------------------------------------
st.markdown(
    '<div class="footer">⚕️ Cet outil est à but éducatif et ne remplace pas un avis médical professionnel.</div>',
    unsafe_allow_html=True,
)