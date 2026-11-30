# QuantPilot Risk AI V2.0

Sous-projet de classification de l’amplitude intrajournalière de la prochaine séance, à partir des deux sources processed existantes. Il ne collecte aucune donnée et n’entraîne rien lors de la construction locale du dataset. L’entraînement est exclusivement prévu dans Google Colab sur CPU.

## Construire le dataset et l’audit localement

Depuis la racine `Bourse`, avec les dépendances du sous-projet installées:

```powershell
python -m pip install -r QuantPilot_Risk_AI/requirements.txt
python -m QuantPilot_Risk_AI.risk_ai
```

Le second appel lit uniquement `data/processed/prices.parquet` et `data/processed/market.parquet`; il génère `QuantPilot_Risk_AI/data/processed/risk_dataset.parquet`, `risk_dataset_info.json` et `reports/data_audit.json`. Il ne s’agit pas d’un entraînement.

## Entraînement Google Colab

1. Placez le dossier `Bourse` dans `Mon Drive/Bourse`. Vérifiez que `data/processed/prices.parquet` et `data/processed/market.parquet` sont présents dans cette copie. Git ignore ces deux fichiers, donc un clone seul ne suffit pas. Le notebook recrée `QuantPilot_Risk_AI/data/processed/risk_dataset.parquet` sur Drive à partir des deux sources.
2. Ouvrez `QuantPilot_Risk_AI/train_risk.ipynb` dans Google Colab, sélectionnez un runtime CPU (GPU désactivé).
3. Exécutez les cellules dans l’ordre. La cellule de configuration définit `BOURSE_DIR`; changez-le si le dépôt est dans un autre dossier Drive.
4. Les checkpoints `reports/checkpoints/` sont persistés dans Drive. Après interruption, remontez Drive et relancez les cellules: les checkpoints correspondant aux mêmes données et au même pli/modèle sont repris.
5. Les rapports et modèles sont écrits dans le sous-projet sur Drive. Les modèles `evaluation.*` servent au test historique; `latest.*` est l’artefact de production réentraîné sur toutes les cibles disponibles.

Le notebook n’effectue pas de recherche exhaustive. Random Forest et LightGBM sont désactivés par défaut (`INCLUDE_CHALLENGERS = False`). Aucun score n’est présumé ou prérempli.

## Récupérer les modèles et démarrer Streamlit

Après exécution Colab, copiez `models/latest.joblib` et `models/latest.json`, ainsi que `data/processed/risk_dataset.parquet` et les rapports CSV gzip, dans les mêmes chemins de `QuantPilot_Risk_AI/` de votre copie locale. Les artefacts de modèles et les données dérivées sont volontairement ignorés par Git.

```powershell
python -m pip install -r QuantPilot_Risk_AI/requirements.txt
Set-Location QuantPilot_Risk_AI
python -m streamlit run app.py
```

La vue «Prochaine séance» présente une prévision calculée après la dernière clôture chargée, clairement signalée comme non observée. La vue de rejeu compare un fichier de prédictions hors échantillon archivé à une cible réalisée; elle refuse la comparaison si les High, Low et Close cibles ne sont pas disponibles.

## Validation logicielle

Tests synthétiques, depuis le dossier `QuantPilot_Risk_AI`: `python -m unittest discover -s tests -v` (ou `python -m pytest tests`). Ils ne déclenchent pas d’entraînement sur les données réelles.

