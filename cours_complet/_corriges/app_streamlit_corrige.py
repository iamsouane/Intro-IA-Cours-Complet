"""Micro-application de diagnostic (TP 8, partie 7) — version corrigée.

Lancer depuis le dossier de ce fichier :   streamlit run app_streamlit_corrige.py

La logique (charger, prédire, journaliser) est dans des fonctions testables sans Streamlit ;
seule la fonction main() importe Streamlit et construit l'interface.
"""
import json
import sqlite3
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd

DOSSIER = Path(__file__).resolve().parent
CHEMIN_MODELE = DOSSIER / "pipeline_diagnostic.joblib"
CHEMIN_RESULTATS = DOSSIER / "resultats_diagnostic.json"
CHEMIN_BASE = DOSSIER / "consultations.db"

# même ordre et mêmes noms de colonnes qu'à l'entraînement
VARIABLES = ["age", "imc", "tension_sys", "glycemie", "spo2", "frequence_resp", "temperature_c",
             "douleur_score", "antecedents", "tabac", "sexe", "traitement_actif"]


def lire_seuil(chemin=CHEMIN_RESULTATS, defaut=0.5):
    """Seuil de décision enregistré avec les résultats (0,5 si le fichier n'existe pas)."""
    try:
        return float(json.loads(Path(chemin).read_text(encoding="utf-8"))["seuil"])
    except (FileNotFoundError, KeyError, ValueError):
        return defaut


def charger_modele(chemin=CHEMIN_MODELE):
    """Charge le pipeline complet (imputation + scaling + rééchantillonnage + modèle)."""
    return joblib.load(chemin)


def initialiser_base(chemin=CHEMIN_BASE):
    """Crée la table des consultations si elle n'existe pas : une colonne par variable saisie."""
    colonnes = ", ".join(f"{v} REAL" for v in VARIABLES)
    with sqlite3.connect(chemin) as con:
        con.execute(f"""CREATE TABLE IF NOT EXISTS consultations (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            horodatage TEXT NOT NULL,
                            {colonnes},
                            probabilite REAL NOT NULL,
                            classe INTEGER NOT NULL)""")


def predire(modele, patient, seuil=None):
    """Renvoie (probabilité de la pathologie, classe prédite) pour un patient donné sous forme de dictionnaire."""
    manquantes = [v for v in VARIABLES if v not in patient]
    if manquantes:
        raise ValueError(f"variables manquantes : {manquantes}")
    seuil = lire_seuil() if seuil is None else seuil
    ligne = pd.DataFrame([patient], columns=VARIABLES).astype(float)
    proba = float(modele.predict_proba(ligne)[0, 1])
    return proba, int(proba >= seuil)


def journaliser(patient, proba, classe, chemin=CHEMIN_BASE):
    """Enregistre une consultation (entrées + prédiction) ; requête paramétrée, jamais de concaténation."""
    noms = ["horodatage"] + VARIABLES + ["probabilite", "classe"]
    valeurs = [datetime.now().isoformat(timespec="seconds")] + [float(patient[v]) for v in VARIABLES] + [proba, classe]
    with sqlite3.connect(chemin) as con:
        con.execute(f"INSERT INTO consultations ({', '.join(noms)}) VALUES ({', '.join('?' * len(noms))})", valeurs)


def historique(chemin=CHEMIN_BASE, n=20):
    """Les n dernières consultations, de la plus récente à la plus ancienne."""
    with sqlite3.connect(chemin) as con:
        return pd.read_sql("SELECT * FROM consultations ORDER BY id DESC LIMIT ?", con, params=(n,))


def main():
    import streamlit as st

    st.set_page_config(page_title="Aide au diagnostic", layout="centered")
    modele = st.cache_resource(charger_modele)()          # chargé une seule fois, pas à chaque clic
    initialiser_base()
    seuil = lire_seuil()

    st.title("Aide au diagnostic")
    st.caption("Outil d'aide à la décision : il ne remplace pas l'avis du clinicien.")
    oui_non = {"non": 0, "oui": 1}
    with st.form("patient"):
        c1, c2, c3 = st.columns(3)
        age = c1.number_input("Âge (ans)", 0, 120, 50)
        imc = c2.number_input("IMC (kg/m²)", 10.0, 70.0, 25.0, step=0.1)
        sexe = c3.selectbox("Sexe", ["F", "M"])
        tension = c1.number_input("Tension systolique (mmHg)", 60, 260, 125)
        glycemie = c2.number_input("Glycémie (mg/dL)", 40.0, 400.0, 100.0)
        spo2 = c3.number_input("SpO2 (%)", 50, 100, 96)
        freq = c1.number_input("Fréquence respiratoire (/min)", 5, 60, 16)
        temp = c2.number_input("Température (°C)", 34.0, 43.0, 37.0, step=0.1)
        douleur = c3.slider("Score de douleur (0-10)", 0, 10, 2)
        antecedents = c1.number_input("Nombre d'antécédents", 0, 10, 1)
        tabac = c2.selectbox("Tabac", list(oui_non))
        traitement = c3.selectbox("Traitement actif", list(oui_non))
        envoye = st.form_submit_button("Calculer le risque")

    if envoye:
        patient = {"age": age, "imc": imc, "tension_sys": tension, "glycemie": glycemie, "spo2": spo2,
                   "frequence_resp": freq, "temperature_c": temp, "douleur_score": douleur,
                   "antecedents": antecedents, "tabac": oui_non[tabac], "sexe": int(sexe == "M"),
                   "traitement_actif": oui_non[traitement]}
        proba, classe = predire(modele, patient, seuil)
        journaliser(patient, proba, classe)
        st.metric("Probabilité de la pathologie", f"{proba:.1%}")
        st.progress(proba)
        if classe:
            st.error(f"Risque ÉLEVÉ (seuil {seuil:.2f}) : examens complémentaires recommandés.")
        else:
            st.success(f"Risque faible (seuil {seuil:.2f}).")

    with st.expander("Journal des consultations"):
        st.dataframe(historique())


if __name__ == "__main__":
    main()
