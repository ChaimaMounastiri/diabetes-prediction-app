# diabetes-prediction-app
🩺 Prédiction du Diabète & Chatbot Médical
Application web développée avec Streamlit qui permet de :
🔍 Prédire le risque de diabète à partir de données médicales saisies par l'utilisateur, grâce à un modèle de Machine Learning.
💬 Poser des questions sur le diabète à un chatbot d'information (définition, symptômes, prévention, facteurs de risque).
> ⚕️ Cet outil est à but éducatif et ne remplace pas un avis médical professionnel.
---
✨ Fonctionnalités
Formulaire de saisie : grossesses, glucose, pression artérielle, épaisseur du pli cutané, insuline, BMI, DPF, âge, historique de tabagisme.
Prédiction instantanée avec un résultat clair (carte verte ou rouge).
Chatbot basé sur la correspondance de texte (`difflib`) avec une petite base de réponses.
Interface moderne avec onglets, dégradés et bulles de discussion.
---
🛠️ Technologies utilisées
Python
Streamlit
Scikit-learn
Pandas / NumPy
Joblib
---
📁 Structure du projet
```
.
├── app.py                # Application Streamlit
├── diabetes_model.pkl    # Modèle entraîné
├── scaler.pkl            # Scaler de normalisation
├── requirements.txt      # Dépendances
└── README.md
```
---
🚀 Installation et lancement
1. Cloner le dépôt
```bash
git clone https://github.com/TON-UTILISATEUR/diabetes-prediction-app.git
cd diabetes-prediction-app
```
2. Installer les dépendances
```bash
pip install -r requirements.txt
```
3. Lancer l'application
```bash
streamlit run app.py
```
L'application s'ouvre sur `http://localhost:8501`.
> 💡 Si la commande `streamlit` n'est pas reconnue : `python -m streamlit run app.py`
---
⚠️ Remarque importante
Les fichiers `diabetes_model.pkl` et `scaler.pkl` doivent être chargés avec la même version de scikit-learn que celle utilisée lors de l'entraînement (voir `requirements.txt`).
---
🌐 Démo en ligne
🔗 Lien de l'application : à ajouter après le déploiement sur Streamlit Community Cloud
---
👩‍💻 Auteure
Chaima Monastiri
GitHub : ChaimaMounastiri
