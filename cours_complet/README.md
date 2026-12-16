# Cours complet d'Introduction à l'IA — par chapitre

Reprise du cours MSI4131 du Dr Seydou Nourou SYLLA (UADB, Master 1 SI/SR), **alignée sur les supports du prof**
(`../supports Cours Intro IA/`) : mêmes chapitres, même ordre des notions.

Chaque dossier de chapitre contient :
- `Support_prof_ChapitreN*.pdf` : les diapositives du prof (copie) ;
- `Cours_ChapitreN.ipynb` : notre cours, déjà exécuté, **orienté pratique** : chaque notion est accompagnée de code à exécuter,
  du calcul « à la main » (NumPy) puis de la version scikit-learn, de vérifications chiffrées, d'« À retenir » et de pièges fréquents ;
- `TP_ChapitreN.ipynb` : un TP au format du prof : complète les cellules `# À COMPLÉTER` (trous `___`), puis réponds aux questions (*Ta réponse :*).

| Chapitre (plan du prof) | Dossier | Support du prof |
|---|---|---|
| 0. Introduction à l'IA, au ML et à l'apprentissage supervisé | `Chapitre0_Introduction_IA_ML` | Cours1, Cours2, chapitre0 |
| 1. K plus proches voisins (KNN) | `Chapitre1_KNN` | chapitre1-knn |
| 2. Arbres de décision | `Chapitre2_Arbres_Decision` | chapitre2-arbre-decision |
| 3. Forêts aléatoires | `Chapitre3_Random_Forest` | chapitre3-random-forest |
| 4. Régression logistique | `Chapitre4_Regression_Logistique` | chapitre4-regression-logistique |
| 5. SVM et noyau RBF | `Chapitre5_SVM_Noyau_RBF` | noyau_RBF, Mastering_SVMs, Cours_SVM (pptx) |
| 6. Perceptron multicouche (MLP, scikit-learn) | `Chapitre6_MLP` | chapitre5-mlp |
| 7. Évaluation des modèles | `Chapitre7_Evaluation` | chapitre6-evaluation |
| 8. Pipeline complet (examen pratique + projet) | `Chapitre8_Pipeline_Complet` | Examen pratique, projet_IA_SISR_UADB_2026 |

**Ordre conseillé** : lire les diapositives du prof, puis le cours rédigé, puis faire le TP une partie à la fois.

**Données** : jeux de scikit-learn, CSV du prof (`../supports Cours Intro IA/datasets/`) et jeux simulés dans `../data/`
(`generer_donnees.py` régénère `diagnostic.csv` et `credit.csv`).
Le TP 8 reprend les 7 parties de l'examen pratique ; l'application Streamlit (`app_streamlit.py`) se lance avec
`streamlit run app_streamlit.py` après `pip install streamlit`.

**Noyau** : `.venv_dl` (scikit-learn 1.9, imbalanced-learn).

**`_corriges/`** : nos corrigés des TP (`TP_ChapitreN_corrige.ipynb`, `app_streamlit_corrige.py`). À n'ouvrir qu'après avoir essayé.

**Erreurs relevées dans les supports** : diapo 5 du ch. 2 (effectifs à 110, gain 0,321 et non 0,297) ; tableau « distance = 4 »
du noyau RBF (c'est une distance au carré) ; exemple IDS du ch. 6-évaluation (98,89 % et non 99,81 %). Les cours le signalent.
