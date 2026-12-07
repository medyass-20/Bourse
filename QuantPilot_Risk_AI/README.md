# QuantPilot Risk AI V2.0

Sous-projet de classification de l’amplitude intrajournalière de la prochaine séance, à partir des deux sources processed existantes. Il ne collecte aucune donnée et n’entraîne rien lors de la construction locale du dataset. L’entraînement est exclusivement prévu dans Google Colab sur CPU.

## Construire le dataset et l’audit localement

Depuis la racine `Bourse`, avec les dépendances du sous-projet installées:

```powershell
python -m pip install -r QuantPilot_Risk_AI/requirements.txt
python -m QuantPilot_Risk_AI.risk_ai
```

Le second appel lit uniquement `data/processed/prices.parquet` et `data/processed/market.parquet`; il génère `QuantPilot_Risk_AI/data/processed/risk_dataset.parquet`, `risk_dataset_info.json` et `reports/data_audit.json`. Il ne s’agit pas d’un entraînement.

### Validation des entrées et journal des exclusions

Les tables sources restent intactes. Le chargement refuse les tables vides, schémas ambigus, doublons, dates manquantes ou invalides (les dates de séance doivent être sans heure ni fuseau), tickers invalides, prix OHLC manquants/non finis/non positifs, volumes manquants/non finis/négatifs et incohérences OHLC. Les tickers sont normalisés en majuscules, avec prise en charge des symboles tels que `BRK.B` et `BRK-B`. Les niveaux S&P 500 et VIX doivent être finis et positifs. Les dates OHLCV doivent appartenir au calendrier de `market.parquet`.

Les calculs sont interrompus à chaque séance manquante par ticker, sans imputation de cours. Chaque fenêtre attend ensuite sa profondeur complète. Les exclusions normales sont consignées dans `reports/dataset_exclusions.csv`, avec `date`, `ticker`, `stage`, `reason`, `missing_features` et, lorsqu'elle est connue, `target_date` :

| Stage | Motif | Traitement |
|---|---|---|
| `features` | `insufficient_history` | Historique initial trop court pour les 22 indicateurs : ligne exclue du dataset. |
| `features` | `historical_gap` | Fenêtre encore incomplète après une séance manquante : ligne exclue du dataset. |
| `features` | `undefined_feature` | Historique assez long mais indicateur non fini, par exemple un ratio avec volume nul : ligne exclue du dataset. |
| `target` | `missing_target_session` | Séance cible connue mais OHLC du titre absents : ligne conservée pour l'inférence, sans label. |
| `target` | `next_session_unavailable` | Calendrier arrêté à J : ligne conservée pour l'inférence, sans label. |

Les compteurs de features exclues et de cibles indisponibles sont distincts dans l'audit. Le calendrier fourni fait autorité : il ne permet pas de détecter une séance absente simultanément de `market.parquet` et des cours.

Pour vérifier la préparation sans écrire de dataset ni toucher aux modèles, utiliser `prepare_dataset(prices, market)` dans `risk_ai.__main__` : la fonction renvoie le dataset et le journal en mémoire. Les résultats de la comparaison locale avant/après l'étape 1 se trouvent dans `reports/step1_validation/` ; le snapshot original du CDC n'est pas présumé identique aux cours actualisés.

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
python -m streamlit run QuantPilot_Risk_AI/app.py
```

La vue «Prochaine séance» présente une prévision calculée après la dernière clôture chargée, clairement signalée comme non observée. La vue de rejeu compare un fichier de prédictions hors échantillon archivé à une cible réalisée; elle refuse la comparaison si les High, Low et Close cibles ne sont pas disponibles.

## Validation logicielle

Tests synthétiques, depuis le dossier `QuantPilot_Risk_AI`: `python -m unittest discover -s tests -v` (ou `python -m pytest tests`). Ils ne déclenchent pas d’entraînement sur les données réelles.

## Signaux J+1 et archivage (étape 2)

Installer les requirements du sous-projet, qui incluent désormais `exchange-calendars`. L'inférence utilise le calendrier de séances NYSE (`XNYS`) pour déterminer J+1, son ouverture et sa clôture en UTC, indépendamment de la disponibilité des cours futurs. Un calendrier explicite peut aussi être fourni au format CSV `date,open,close`, avec des horaires munis d'un fuseau. Dans ce cas, l'absence de J ou de la prochaine séance est une erreur explicite; aucune extrapolation par jour civil n'est faite. Le calendrier explicite doit être une grille complète des séances sur sa période.

`load_bundle()` calcule le SHA-256 des octets réellement chargés et vérifie l'empreinte et les métadonnées déclarées. `predict_frame()` conserve ses anciennes colonnes et ajoute les dates, le modèle, les seuils et les horodatages. `issue_signals()` calcule puis archive, ou retrouve un signal identique déjà conservé. Le dashboard appelle cette dernière fonction, sans changement de présentation.

Par défaut, les archives sont dans `QuantPilot_Risk_AI/signals/signals.sqlite3`. SQLite conserve séparément les signaux et les résultats, avec transactions, identifiants déterministes et interdiction d'écraser ou de supprimer les lignes via l'API. Les reprises identiques, y compris concurrentes, rendent les horodatages originaux. Une modification des features ou des seuils pour une même clé est signalée comme conflit; elle ne remplace pas l'archive.

Les types sont `prospective` et `historical_replay`. Un nouveau signal prospectif doit être calculé et archivé entre la clôture de J et l'ouverture de J+1; les contrôles utilisent l'horloge réelle UTC, y compris après attente du verrou d'écriture. Une reprise d'un signal prospectif déjà conservé reste possible après l'ouverture. Le mode automatique du dashboard retrouve d'abord l'archive existante, sinon choisit le type selon l'heure. Un rejeu conserve son heure réelle de génération : il n'est jamais antidaté ni présenté comme une émission prospective ou comme une preuve hors échantillon.

`associate_results(prices, archive_path)` associe les cours de la séance cible uniquement après sa clôture. L'amplitude et sa classe utilisent le `q` de chaque signal archivé. Les signaux sans cours cibles restent `pending`; les résultats disponibles passent à `observed`. Le signal original reste intact. Un résultat déjà observé est conservé; des cours révisés incompatibles provoquent un conflit, sans écrasement. Cette association se lance par l'API ou avec `--with-results`; aucun ordonnanceur n'est ajouté à cette étape.

### Exemple local en rejeu historique, sans entraînement

Depuis la racine `Bourse`, cette commande utilise le modèle existant et un extrait explicite du calendrier XNYS pour les séances concernées. Elle fonctionne donc aussi sans import du calendrier installé pour cet exemple :

```powershell
python -m QuantPilot_Risk_AI.risk_ai.signals --signal-date 2026-11-20 --kind historical_replay --tickers AAPL MSFT --calendar QuantPilot_Risk_AI/reports/step2_example/nyse_sessions.csv --archive QuantPilot_Risk_AI/reports/step2_example/signals.sqlite3 --export QuantPilot_Risk_AI/reports/step2_example/signals_with_results.csv --with-results
```

La cible est le lundi 23 novembre. L'export contient le signal d'origine et le résultat observé. Relancer la commande rend les mêmes identifiants et horodatages sans doublon. Les CSV d'export peuvent être régénérés; les tables d'archive sont conservées. Pour les autres dates, omettre `--calendar` afin d'utiliser XNYS installé, ou fournir une grille adaptée. Aucun fichier de prix, dataset d'entraînement ou modèle n'est réécrit.

## Dashboard et fiche action F05/F06 (étape 3)

Le tableau affiche la classe prédite, le score de la classe « Amplitude élevée », J, J+1, la clôture ajustée utilisée et le statut du signal. Un score de 0,23 s'affiche toujours à 23 %, même pour une classe normale. La colonne de prix cible est supprimée. Les CSV conservent le score original entre 0 et 1 et les métadonnées d'inférence, indépendamment du format en pourcentage de l'interface.

La fiche action regroupe la classe, le score non calibré, les deux dates, le seuil d'amplitude q et le seuil de décision du score. Elle présente l'historique du cours et les indicateurs récents jusqu'à J, puis, séparément, le résultat observé de J+1 lorsqu'il est déjà archivé. Le statut « Prospectif » ou « Rejeu historique » provient du signal original, sans réétiquetage selon l'heure de consultation. Les informations de traçabilité sont disponibles dans un expandeur.

Pour consulter l'exemple de l'étape 2 :

```powershell
python -m streamlit run QuantPilot_Risk_AI/app.py
```

Dans la barre latérale, choisir **Signaux archivés**, puis **Exemple archivé AAPL / MSFT**, la séance du **20/11/2026** et **MSFT** dans « Fiche action ». La cible est le **23/11/2026**, le statut est **Rejeu historique** et le score de classe élevée s'affiche à **95,4 %**. La consultation utilise une connexion SQLite en lecture seule et ne régénère aucun signal de cette archive.

Les filtres ticker/classe s'appliquent au tableau, à la fiche et à l'export. La vue « Rejeu hors échantillon » conserve son export historique et sa fiche lors des changements de filtres. Les métadonnées absentes des anciens rapports, notamment le seuil de décision, restent marquées « Non archivé » ; elles ne sont pas reprises du modèle latest.

