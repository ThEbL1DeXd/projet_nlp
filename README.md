# Projet TALN — Sujet 5 : Recherche d'information hybride avec reclassement

**Filière :** IA & Science des Données (5e année) — EMSI Rabat  
**Année universitaire :** 2026/2027  
**Cahier des charges :** `Projets_5IA_SD.pdf` (Sujet 5)

Ce dépôt contient la **Partie 1 (Membre A)** du projet, nettoyée, exécutée et prête à être reprise par le binôme (**Membre B**) pour développer la **Partie 2** (reclassement Cross-Encoder, volet avancé par apprentissage contrastif, ablation/tests statistiques, analyse des erreurs et rédaction de l'article de 7 pages maximum).

---

## Structure du dépôt

```text
projet_nlp/
├── data/
│   ├── corpus_passages.csv      # 320 passages documentaires (3 domaines, auteurs anonymisés)
│   └── questions_eval.csv       # 100 questions d'évaluation (76 % rédigées par un autre auteur)
├── outputs/
│   ├── fig1_eda.png             # Répartition par domaine et distribution de l'indice de Jaccard
│   └── resultats_partie1.csv    # Scores comparatifs de la Partie 1 (BM25, Dense, Hybride RRF)
├── sujet5_recherche_hybride.ipynb  # Notebook exécuté de bout en bout (Partie 1 + zone TODO Membre B)
├── Projets_5IA_SD.pdf           # Énoncé officiel des projets
├── nlp.txt                      # Consignes et modalités de rendu
├── requirements.txt             # Dépendances Python
├── .gitignore                   # Fichiers exclus du suivi Git
└── README.md                    # Documentation du projet
```

---

## Travail déjà réalisé — Partie 1 (Membre A)

1. **Construction et exploration des données** :
   - **320 passages** répartis sur 3 domaines : `academic_regulations` (105), `nlp_ml_courses` (110) et `python_data_docs` (105).
   - **100 questions d'évaluation**, dont **76,0 %** formulées par un autre membre que l'auteur du passage (`Membre_A` / `Membre_B`, données anonymisées).
   - Chevauchement lexical moyen (indice de **Jaccard**) entre question et passage pertinent : **`0,127`**.
2. **Métriques d'évaluation unifiées** : `Recall@1`, `Recall@5`, `Recall@10`, `MRR`, `nDCG@10` et latence (ms/requête).
3. **Base de référence lexicale** : `BM25Okapi` (`rank_bm25`).
4. **Recherche dense** : `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions, vecteurs normalisés L2) + index exact `faiss.IndexFlatIP`.
5. **Fusion hybride RRF pondérée** : $w_{\text{BM25}} = 0{,}35$, $w_{\text{Dense}} = 0{,}65$, $k_{\text{RRF}} = 60$ (les scores BM25 nuls sont ignorés pour éviter le bruit).

### Résultats actuels (Partie 1 — 100 questions)

| Configuration | Recall@1 | Recall@5 | Recall@10 | MRR | nDCG@10 | Latence (ms/req) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. BM25 (Base) | 0,62 | 0,76 | 0,83 | 0,6933 | 0,7199 | 1,32 |
| 2. Dense (Pré-entraîné) | 0,84 | 0,97 | 0,99 | 0,8975 | 0,9197 | 20,83 |
| 3. Hybride RRF (Base) | 0,77 | 0,95 | 0,98 | 0,8459 | 0,8777 | 22,65 |

---

## Travail restant pour le binôme — Partie 2 (Membre B)

La section finale de `sujet5_recherche_hybride.ipynb` expose déjà toutes les fonctions et variables nécessaires (`corpus_df`, `questions_df`, `passage_par_id`, `rechercher_bm25`, `rechercher_dense`, `fusion_rrf`, `evaluer_systeme`, `tous_resumes`, `tous_details`, `toutes_predictions`).

À implémenter dans la suite du notebook et dans l'article :
1. **Reclassement par Cross-Encoder** (ex. `cross-encoder/ms-marco-MiniLM-L-6-v2` sur les *K* meilleurs candidats de la fusion hybride).
2. **Volet avancé** : génération automatique de paires `(question, passage)` depuis le corpus, filtrage automatique (longueur, filtre anti-fuite contre `questions_eval.csv`, cohérence sémantique), et **fine-tuning contrastif** (InfoNCE) du bi-encodeur.
3. **Étude d'ablation complète et sensibilité** (comparaison des variantes avant/après fine-tuning et sensibilité au paramètre `top_k` du Cross-Encoder).
4. **Tests de signification statistique** (test apparié de Wilcoxon sur `MRR` et `nDCG@10`).
5. **Analyse qualitative des erreurs** avec exemples concrets commentés.
6. **Rédaction de l'article** (7 pages maximum : problème, état de l'art, données, méthode, expériences, résultats, analyse des erreurs, limites, aspects éthiques et références).

---

## Installation et exécution

```bash
# 1. Créer et activer un environnement virtuel (recommandé)
python -m venv .venv
# Windows (PowerShell) :
.\.venv\Scripts\Activate.ps1
# Linux / macOS :
source .venv/bin/activate

# 2. Installer les dépendances
pip install -r requirements.txt

# 3. Exécuter le notebook de haut en bas sans erreur
jupyter nbconvert --to notebook --execute --inplace sujet5_recherche_hybride.ipynb
```
