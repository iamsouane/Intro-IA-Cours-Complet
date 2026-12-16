"""Génération des jeux de données simulés du cours d'Introduction à l'IA.

Lancer depuis n'importe où :  python generer_donnees.py
Chaque fonction écrit un fichier CSV dans le dossier de ce script (graine fixe : résultats reproductibles).
"""
from pathlib import Path

import numpy as np
import pandas as pd

DOSSIER = Path(__file__).resolve().parent


def generer_diagnostic(n=1500, graine=42):
    """Jeu médical tabulaire (chapitres 7 et 8) : diagnostic d'une pathologie.

    Mêmes variables que les mini-jeux « diagnostic_simple » du prof, mais :
    - classes DÉSÉQUILIBRÉES : environ 15 % de patients malades (malade = 1) ;
    - imperfections réalistes : ~2-4 % de valeurs manquantes par colonne, quelques valeurs aberrantes
      (erreurs de saisie : SpO2 saisie x10, température en dixièmes, IMC à 0, âge à 999).
    """
    rng = np.random.default_rng(graine)
    age = rng.normal(52, 16, n).clip(18, 92).round()
    sexe = rng.choice(["F", "M"], n)
    tabac = rng.choice(["non", "oui"], n, p=[0.7, 0.3])
    imc = rng.normal(26, 4.5, n).clip(15, 48).round(2)
    antecedents = rng.poisson(1.5, n).clip(0, 6)
    traitement_actif = rng.choice(["non", "oui"], n, p=[0.6, 0.4])

    # facteur de risque latent : il influence les mesures cliniques ET le diagnostic
    risque = (0.035 * (age - 52) + 0.06 * (imc - 26) + 0.35 * (antecedents - 1.5)
              + 0.6 * (tabac == "oui") + rng.normal(0, 1, n))
    tension_sys = (125 + 9 * risque + rng.normal(0, 12, n)).round()
    glycemie = (100 + 14 * risque + rng.normal(0, 18, n)).clip(60, 320).round(2)
    spo2 = (96 - 1.3 * risque + rng.normal(0, 1.6, n)).clip(80, 100).round()
    frequence_resp = (16 + 1.4 * risque + rng.normal(0, 2.5, n)).clip(10, 34).round()
    temperature_c = (37.0 + 0.25 * risque + rng.normal(0, 0.45, n)).round(2)
    douleur_score = (2.5 + 0.9 * risque + rng.normal(0, 1.8, n)).clip(0, 10).round()

    # diagnostic : modèle logistique, intercept réglé pour ~15 % de positifs
    logit = -2.7 + 1.35 * risque + 0.25 * (sexe == "M") - 0.3 * (traitement_actif == "oui")
    malade = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

    df = pd.DataFrame({
        "age": age, "imc": imc, "tension_sys": tension_sys, "glycemie": glycemie, "spo2": spo2,
        "frequence_resp": frequence_resp, "temperature_c": temperature_c, "douleur_score": douleur_score,
        "antecedents": antecedents, "tabac": tabac, "sexe": sexe, "traitement_actif": traitement_actif,
        "malade": malade,
    })

    # valeurs aberrantes ponctuelles (erreurs de saisie)
    idx = rng.choice(n, 8, replace=False); df.loc[idx, "spo2"] = df.loc[idx, "spo2"] * 10
    idx = rng.choice(n, 6, replace=False); df.loc[idx, "temperature_c"] = df.loc[idx, "temperature_c"] * 10
    idx = rng.choice(n, 4, replace=False); df.loc[idx, "imc"] = 0.0
    idx = rng.choice(n, 3, replace=False); df.loc[idx, "age"] = 999

    # valeurs manquantes (jamais dans la cible)
    for col, taux in [("age", 0.02), ("imc", 0.03), ("tension_sys", 0.04), ("glycemie", 0.04), ("spo2", 0.03),
                      ("frequence_resp", 0.02), ("temperature_c", 0.02), ("antecedents", 0.02),
                      ("tabac", 0.03), ("sexe", 0.01)]:
        df.loc[rng.random(n) < taux, col] = np.nan

    df.to_csv(DOSSIER / "diagnostic.csv", index=False)
    return df


def generer_credit(n=2000, graine=7):
    """Jeu de défaut de crédit (cours du chapitre 8) : une banque prédit si un client fera défaut.

    ~12 % de défauts (classes déséquilibrées), variables numériques et catégorielles, valeurs manquantes,
    quelques revenus aberrants (saisis en FCFA x100), catégories écrites de façon hétérogène et 15 doublons.
    """
    rng = np.random.default_rng(graine)
    age = rng.normal(40, 11, n).clip(20, 75).round()
    revenu = np.exp(rng.normal(np.log(350_000), 0.5, n)).round(-3)                 # FCFA par mois
    duree_mois = rng.choice([6, 12, 18, 24, 36, 48, 60], n)
    montant = (revenu * rng.uniform(1, 12, n)).round(-3)
    mensualite = montant / duree_mois
    taux_endettement = (100 * mensualite / revenu).round(1)
    anciennete_emploi = rng.exponential(6, n).clip(0, 40).round(1)
    nb_credits = rng.poisson(0.8, n).clip(0, 5)
    retards_12m = rng.poisson(0.4, n).clip(0, 8)
    type_contrat = rng.choice(["CDI", "CDD", "Indépendant", "Sans emploi"], n, p=[0.5, 0.25, 0.18, 0.07])
    region = rng.choice(["Dakar", "Thiès", "Diourbel", "Saint-Louis", "Kaolack"], n, p=[0.4, 0.2, 0.15, 0.13, 0.12])
    proprietaire = rng.choice(["non", "oui"], n, p=[0.6, 0.4])

    logit = (-3.0 + 0.045 * (taux_endettement - 40) + 0.7 * retards_12m + 0.35 * nb_credits
             - 0.06 * anciennete_emploi - 0.5 * (proprietaire == "oui")
             + 0.6 * (type_contrat == "CDD") + 1.2 * (type_contrat == "Sans emploi") - 0.01 * (age - 40)
             + rng.normal(0, 0.6, n))
    defaut = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

    df = pd.DataFrame({
        "age": age, "revenu_mensuel": revenu, "montant_credit": montant, "duree_mois": duree_mois,
        "taux_endettement": taux_endettement, "anciennete_emploi": anciennete_emploi, "nb_credits_en_cours": nb_credits,
        "retards_paiement_12m": retards_12m, "type_contrat": type_contrat, "region": region,
        "proprietaire": proprietaire, "defaut": defaut,
    })
    # imperfections
    idx = rng.choice(n, 10, replace=False); df.loc[idx, "revenu_mensuel"] *= 100          # erreurs de saisie
    idx = rng.choice(n, 60, replace=False); df.loc[idx, "type_contrat"] = df.loc[idx, "type_contrat"].str.lower() + " "
    for col, taux in [("age", 0.02), ("revenu_mensuel", 0.04), ("anciennete_emploi", 0.05),
                      ("taux_endettement", 0.02), ("type_contrat", 0.02), ("region", 0.02)]:
        df.loc[rng.random(n) < taux, col] = np.nan
    df = pd.concat([df, df.sample(15, random_state=graine)], ignore_index=True)           # doublons
    df.to_csv(DOSSIER / "credit.csv", index=False)
    return df


if __name__ == "__main__":
    d = generer_diagnostic()
    print("diagnostic.csv :", d.shape, f"| malades : {d['malade'].mean():.1%}",
          f"| manquants : {int(d.isna().sum().sum())}")
    c = generer_credit()
    print("credit.csv     :", c.shape, f"| défauts : {c['defaut'].mean():.1%}",
          f"| manquants : {int(c.isna().sum().sum())} | doublons : {int(c.duplicated().sum())}")
