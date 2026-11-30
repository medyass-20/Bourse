# Bourse X

### AI-Powered Stock Analysis & Portfolio Optimization

**Bourse X** is a FinTech project that aims to develop an intelligent financial decision-support platform by combining **Machine Learning, stock market analysis, and portfolio optimization**.

The project focuses on analyzing US financial markets, identifying potentially outperforming stocks, and optimizing investment capital allocation while minimizing estimated portfolio risk.

Developed by a team of six Computer Science Engineering students, Bourse X brings together Artificial Intelligence, Data Engineering, Quantitative Finance, and Software Engineering.

## QuantPilot Risk AI V2.0 — pipeline actif

Le nouveau projet classe les actions selon l’amplitude intrajournalière attendue à la prochaine séance. Son code, son notebook d’entraînement Colab CPU et ses instructions se trouvent dans [QuantPilot_Risk_AI](QuantPilot_Risk_AI/README.md). Les anciens scripts et résultats sont conservés pour comparaison, mais ils ne font pas partie de ce pipeline.

## QuantPilot — ancienne expérience ouverture-à-clôture J+1 (archive)

L’ancien parcours se trouve dans `src/train_model.ipynb`. Il était conçu pour
Google Colab gratuit sur CPU et utilise directement, depuis Google Drive :

- `data/processed/dataset_full.parquet` (263 409 lignes et 24 indicateurs) ;
- `data/processed/prices.parquet` (OHLC ajustés et nettoyés) ;
- `data/processed/market.parquet`.

Le notebook recalcule la cible `close(J+1) / open(J+1) - 1` sans reprendre le
filtre des anciens labels. Il compare quatre règles, une logistique Top 5 et un
LambdaRank, sauvegarde chaque couple méthode/pli de manière reprenable, réserve
la dernière année comme test rétrospectif hors sélection, puis réentraîne le candidat retenu
sur toutes les cibles connues à la date de coupure. Le candidat est conservé
hors du modèle quotidien actuel.

Le dépôt est attendu dans `Mon Drive/Bourse`. La première cellule définit
les chemins des Parquet et des résultats. Exécuter Configuration, Installation,
Audit, Validation, Verdict et Réentraînement final dans Colab sur CPU. Après
une déconnexion, relancer les mêmes cellules. Les checkpoints terminés sont
vérifiés puis réutilisés dans le même environnement.

Pour un classement quotidien, exécuter Configuration, Installation et la
cellule de la partie B. Dans `DAILY_DATA_DIR`, fournir `prices.parquet` et
`market.parquet` nettoyés et mis à jour jusqu'à la dernière clôture, avec
l'historique complet et la même base d'ajustement. Utiliser un dossier distinct
si le snapshot d'entraînement doit rester disponible pour reprendre une
expérience. Pour relire un signal existant, renseigner `ARCHIVE_DATE`.

Le chiffre 41,32 % ne décrit pas cette expérience : il reste seulement le
repère historique de l'ancienne cible « Top 30 % clôture-à-clôture ».

## QuantPilot — ancienne expérience clôture-à-clôture (archive)

<details>
<summary>Instructions de l'ancien notebook, conservées à titre historique</summary>

### Premier lancement dans Google Colab (CPU)

1. **Configurer le projet.** Copie le projet dans `Mon Drive/Bourse`, en conservant le dossier `src/`, le fichier `tickers.txt` et les données déjà disponibles. Ouvre [src/train_model.ipynb](src/train_model.ipynb) dans Colab, ou dans VS Code avec un kernel Colab. Lance la première cellule de configuration et autorise l'accès à Drive. Elle installe les dépendances du modèle et place le kernel à la racine du projet. Si ton dossier porte un autre nom, adapte `PROJECT`.
2. **Préparer les données selon ton point de départ.** Suis la ligne correspondante du tableau ci-dessous, puis exécute **« Préparer et vérifier les données »**. Cette cellule contrôle notamment les couples date/ticker et les labels. Les fichiers `dataset_info.json` et `dataset.info.json` sont des rapports ; les observations d'entraînement se trouvent dans `dataset.parquet`.
3. **Entraîner une fois.** Lance **« Entraîner ma v2 dans Colab »**. Au premier lancement, cette cellule entraîne la régression logistique à 13 indicateurs et écrit `model.joblib` et `metadata.json` dans `models/quantpilot_top_rest_v2_colab/` sur Drive. Les lancements suivants réutilisent cette version. Laisse `COMPARER = False` pour le parcours courant ; la comparaison historique sur quatre plis est facultative.
   Pour essayer les **24 indicateurs**, mets `COMPARER_24 = True` dans la configuration et lance seulement **« Comparer 13 et 24 indicateurs »**. La cellule crée `dataset_full.parquet` à partir des prix nettoyés et compare les deux jeux sur les mêmes observations de validation. Le modèle quotidien à 13 indicateurs reste sauvegardé séparément.
   Pour régler LightGBM sur les mêmes 24 indicateurs **dans ton kernel Colab CPU**, copie sur Drive `src/compare_lgbm24.py`, `src/quantpilot.py`, `src/features.py`, le notebook et les fichiers `data/processed/dataset_full.parquet`, `prices.parquet`, `market.parquet`. Le script doit être exactement à `Mon Drive/Bourse/src/compare_lgbm24.py` (pas à la racine de `Bourse`) ; garde aussi `quantpilot.py` et `features.py` dans ce même dossier `src/`. Lance la cellule de configuration du notebook, puis la dernière cellule **« Comparer logistique 24 et LightGBM réglé »**. Elle lance huit configurations et quatre validations externes, puis écrit les mesures dans `reports/lightgbm24_top30_v1/` et le candidat dans `models/quantpilot_lgbm24_candidate_v1/` sur Drive. Ces dossiers doivent être absents avant le premier lancement ; une relance affiche les résultats existants sans réentraîner. La version quotidienne reste `v2_13` jusqu'à un changement explicite de `MODEL_VERSION`. Le test final 2025–2026 a déjà été consulté lors d'essais précédents : cette expérience ne le réutilise pas pour choisir les paramètres et ne prétend pas fournir une confirmation indépendante.
4. **Produire le classement.** Suis les étapes de la section suivante pour charger les indicateurs de la séance et afficher le Top 5.

| Données déjà présentes sur Drive | Étapes à exécuter |
|---|---|
| `data/processed/dataset.parquet` | Passe directement à la cellule **« Préparer et vérifier les données »**. Garde aussi les fichiers de prix et de marché nettoyés pour les contrôles sur les clôtures. |
| `data/processed/prices.parquet` et `data/processed/market.parquet` | La même cellule lance automatiquement `src.features` pour construire le dataset. |
| `data/raw/prices/prices.parquet` et `data/raw/market/market.parquet` | La même cellule lance `src.process_data` (nettoyage), puis `src.features` (indicateurs et labels). |
| Aucun de ces Parquet | Après la configuration, exécute les deux lignes ci-dessous dans une cellule Colab pour télécharger l'historique de `tickers.txt`. Une fois le téléchargement terminé avec succès, lance **« Préparer et vérifier les données »**. |

```python
%pip install yfinance==1.7.0
%run -m src.ingestion
```

### Classement quotidien avec le modèle sauvegardé

1. Dans une nouvelle session Colab, lance la **cellule de configuration** pour monter Drive et retrouver le modèle.
2. Exécute **« Préparer la séance dans Drive »**. Laisse `DATE_SIGNAL = None` pour la dernière clôture : à partir de 17 h à New York, [src/prepare_session.py](src/prepare_session.py) récupère les cours et génère directement `data/processed/seance.parquet` dans Drive. Pour rejouer une séance déjà dans le dataset, indique par exemple `DATE_SIGNAL = "2026-11-09"`. Vérifie la date affichée avant de lancer le classement.

3. **Avant l'ouverture de la prochaine séance**, lance **« Classer une nouvelle séance »**. Lis `date` (séance du signal), `target_date` (séance visée) et `rank` (les rangs 1 à 5 forment le Top 5). Le statut **« Signal prospectif enregistré »** confirme que le classement complet et celui du momentum ont été consignés dans `models/quantpilot_top_rest_v2_colab/paper/AAAA-MM-JJ.csv`. Aucun entraînement n'est nécessaire à cette étape.

Si `seance.parquet` manque, le notebook affiche un **aperçu historique** sur la dernière date de `dataset.parquet`. Si le lot existe mais que la fenêtre de dépôt est passée, le classement s'affiche comme **simulation historique ou hors fenêtre de dépôt**. Dans ces deux cas, aucun nouveau signal prospectif n'est enregistré.

</details>

## Project Objectives

The platform aims to address three fundamental questions:

1. **Stock Analysis & Prediction:** Which stocks are most likely to outperform others in the market?
2. **Portfolio Optimization:** How should investment capital be distributed among selected stocks to minimize estimated risk?
3. **Strategy Evaluation:** How would the proposed investment strategy have performed on historical market data?

The ultimate goal is to transform financial data into actionable analytical insights through an integrated and interactive platform.

## How It Works

Bourse X is designed around two complementary engines:

### 1. AI-Powered Stock Selection

A Machine Learning model analyzes historical stock market data and financial indicators to identify stocks with the highest estimated probability of relative outperformance.

Rather than predicting exact future stock prices, the model focuses on **ranking stocks according to their potential performance relative to other stocks**.

### 2. Intelligent Portfolio Optimization

Using the stocks selected by the AI model, a portfolio optimization engine based on **Modern Portfolio Theory (Markowitz)** determines how to distribute investment capital.

The objective is to minimize estimated portfolio risk while respecting allocation and diversification constraints.

### 3. Historical Strategy Evaluation

A backtesting component evaluates the combined stock selection and portfolio optimization strategy using historical market data.

This allows the project to analyze historical performance, assess financial risk, and compare the proposed strategy against market benchmarks.

## Project Vision

Bourse X aims to demonstrate how Artificial Intelligence and quantitative financial methods can work together to support more structured, data-driven investment decisions.

The project emphasizes:

- Data-driven financial analysis
- Machine Learning for stock ranking
- Risk-aware capital allocation
- Historical strategy evaluation
- Modular and maintainable software architecture

## Project Information

- **Type:** Academic Artificial Intelligence / FinTech Project
- **Domain:** Stock Market Analysis & Portfolio Management
- **Target Market:** US Stock Market
- **Team:** 6 Computer Science Engineering Students
- **Development Approach:** Collaborative and iterative
- **Project Status:** Under Development

---

**Disclaimer:** Bourse X is an educational and research project. It does not provide financial advice, guarantee investment returns, or execute real financial transactions.
