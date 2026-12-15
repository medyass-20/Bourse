# QuantPilot Risk AI V2.0

Sous-projet de classification de l’amplitude intrajournalière de la prochaine séance, à partir des deux sources processed existantes. Il ne collecte aucune donnée et n’entraîne rien lors de la construction locale du dataset. L’entraînement est exclusivement prévu dans Google Colab sur CPU.

Pour reproduire la version Linux avec Caddy et le cycle systemd, consulter le [guide Azure](deploy/azure/README.md).

## Lancer la démo QuantAmplitude

Dans PowerShell, avec Git et Python 3.11 disponibles, cloner la branche `QPAI` et créer un environnement Python local.

```powershell
git clone --branch QPAI https://github.com/medyass-20/Bourse.git
Set-Location Bourse
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r QuantPilot_Risk_AI/requirements.txt
.\.venv\Scripts\python.exe QuantPilot_Risk_AI/reports/step6_final/launch_app.py --serve --profile QuantPilot_Risk_AI/config/runtime_recent.json --port 8537
```

Ouvrir [QuantAmplitude dans le navigateur](http://127.0.0.1:8537). Le profil `runtime_recent.json` utilise des chemins relatifs. L’archive historique 2026 est incluse dans Git et la démo fonctionne sans tâche Windows. En l’absence de la tâche `QuantAmplitude-DailyCycle`, le bandeau du compte à rebours affiche **Prochain passage indisponible**.

1. Dans le menu **Navigation** en haut de la page, choisir **Prévisions vs résultats observés**.
2. Cliquer sur **Charger l’historique 2026**, puis choisir **Une séance** et la cible **04/12/2026**. Le tableau affiche 100 lignes. Pour MSFT, la classe prédite est « Amplitude normale », la classe observée est « Amplitude élevée » et le statut est « Incorrecte », avec une amplitude réelle de 2,90 %.
3. Cliquer sur **Exporter le tableau CSV** pour télécharger la sélection dans `quantamplitude_comparaison.csv`.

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

Pour consulter l'exemple de l'étape 2, [lancer la démo](#lancer-la-démo-quantamplitude). Dans le menu **Navigation** en haut de la page, choisir **Signaux archivés**, puis **Exemple archivé AAPL / MSFT**, la séance du **20/11/2026** et **MSFT** dans « Fiche action ». La cible est le **23/11/2026**, le statut est **Rejeu historique** et le score de classe élevée s'affiche à **95,4 %**. La consultation utilise une connexion SQLite en lecture seule et ne régénère aucun signal de cette archive.

Les filtres ticker/classe s'appliquent au tableau, à la fiche et à l'export. La vue « Rejeu hors échantillon » conserve son export historique et sa fiche lors des changements de filtres. Les métadonnées absentes des anciens rapports, notamment le seuil de décision, restent marquées « Non archivé » ; elles ne sont pas reprises du modèle latest.

## Prévisions vs résultats observés

Après avoir [lancé la démo](#lancer-la-démo-quantamplitude), sélectionner **Prévisions vs résultats observés** dans le menu du haut. La vue rassemble **Historique 2026** et les lots de **Suivi quotidien** lorsqu’ils sont disponibles. Le filtre **Archives** permet de choisir les sources et chaque `signal_id` est compté une seule fois.

Cette vue lit exclusivement les archives SQLite en `mode=ro`, avec la jointure existante entre `signals` et `outcomes` sur `signal_id`. Elle fonctionne sans dataset ni modèle chargé et ne déclenche ni téléchargement, ni inférence, ni entraînement, ni association de résultats. Les filtres portent sur la séance cible, le ticker, le type de signal et le modèle archivé.

Le tableau affiche J, J+1, la classe prédite, le score de classe élevée, le seuil d'amplitude q du signal, l'amplitude réelle, la classe observée et le statut **Correcte**, **Incorrecte** ou **En attente**. Les signaux sans résultat restent visibles et sont exclus du dénominateur du taux de réussite. Une sélection sans résultat affiche un taux indisponible, jamais 0 % de réussite.

Les compteurs décrivent la sélection. Le taux et la matrice de confusion sont calculés séparément pour chaque type de signal et chaque SHA-256 de modèle. Les lignes de la matrice représentent la réalité, les colonnes la prévision ; les fausses alertes et amplitudes élevées manquées sont explicitées. Un rejeu historique n'est jamais compté comme suivi prospectif.

Pour la démonstration : sélectionner la cible **23/11/2026**, type **Rejeu historique**. **MSFT** est une prévision correcte et **AAPL** une prévision incorrecte. L'archive historique du nouveau modèle contient 55 prévisions correctes sur 100 évaluées. Pour les résultats en attente, sélectionner le type **Prospectif** et consulter les lignes dont le résultat n'est pas encore archivé. La consultation ne récupère pas les cours manquants.

### Comparer plusieurs séances et préparer de nouveaux rejeux

Les dates initialement proposées (23/11 et 07/12/2026) étaient celles des signaux déjà archivés dans les deux sources sélectionnées. Elles ne représentaient pas la couverture des cours : les sources principales vont du 19/11/2015 au 27/11/2026 ; le snapshot prospectif séparé va du 08/05 au 04/12/2026. L'expandeur **Calendrier et couverture des données** montre les périodes réellement présentes et la séance J précédant chaque cible sélectionnée.

Dans la vue de comparaison, choisir **Une séance**, **Plusieurs séances**, **Plage de dates** avec des bornes inclusives, **Par mois** ou **Par année**. Les listes sont alimentées exclusivement par les archives sélectionnées, à partir du 01/01/2026. **Rechercher une date non archivée** permet de saisir une autre date précise. Le calendrier NYSE exclut les jours fermés et détermine J, y compris après un week-end ou un jour férié. Une cible sans signal affiche **Aucun signal archivé**, tandis qu'un signal dont le résultat manque reste **En attente**. L'interface ne crée aucun rejeu.

Pour préparer trois séances historiques depuis la racine `Bourse` :

```powershell
python -B -m QuantPilot_Risk_AI.risk_ai.batch_replay --targets 2026-11-12 2026-11-19 2026-11-23
```

Pour une plage inclusive de cibles, utiliser à la place :

```powershell
python -B -m QuantPilot_Risk_AI.risk_ai.batch_replay --start 2026-11-18 --end 2026-11-23
```

La commande utilise les cours processed principaux par défaut et les modèles de l'expérience de l'étape 5. `--prices`, `--market` et `--models-dir` permettent de choisir explicitement d'autres fichiers existants ; aucun téléchargement ni entraînement n'est effectué. Les indicateurs causaux sont calculés une fois par source et chaque prévision reçoit uniquement les 22 indicateurs de sa séance J. Les tests vérifient l'identité avec des calculs séparés tronqués à chaque J, ainsi que l'invariance aux modifications après J. `latest` est choisi seulement si ses dates d'entraînement, cibles comprises, sont antérieures à J+1 et au plus égales à J. Sinon, `evaluation` est utilisé s'il respecte ces conditions ; à défaut, la cible est refusée avec son motif. Le rapport détaille aussi les historiques incomplets et les données manquantes.

Les nouvelles sorties restent séparées dans `reports/historical_replays/` : `signals.sqlite3`, `signals.csv` et `signals.report.json`. Une relance identique conserve les identifiants et horodatages originaux, sans doublon ; un contenu incompatible provoque un conflit. Les résultats sont associés avec le q archivé seulement après la clôture cible et lorsque ses cours sont disponibles. Ces signaux sont des **rejeux historiques**, jamais des émissions prospectives ; les cours ajustés actuels ne reconstituent pas nécessairement les données telles qu'elles étaient publiées à l'époque.

Pour la démo multi-séances, sélectionner **Archives → Rejeux historiques par lot**, puis les cibles **12/11/2026**, **19/11/2026** et **23/11/2026**. Leurs séances J sont respectivement les **11/11**, **18/11** et **20/11**. La première utilise le modèle d'évaluation ; les deux autres le modèle final. Les statistiques restent séparées par empreinte de modèle et par type de signal. Avec une plage, les séances sans archive sont signalées sans entrer dans le dénominateur des performances.

### Historique 2026 complet selon les sources locales disponibles

L’archive 2026 est fournie avec le dépôt. Pour recalculer la couverture et préparer une archive annuelle à partir des sources locales, exécuter les commandes suivantes depuis `Bourse`.

```powershell
python -B -m QuantPilot_Risk_AI.risk_ai.batch_replay --year 2026 --include-recent --assess-only
python -B -m QuantPilot_Risk_AI.risk_ai.batch_replay --year 2026 --include-recent
```

`--year` utilise une nouvelle archive `reports/historical_replays/2026/signals.sqlite3`, sans modifier les archives précédentes. Les exports et preuves sont `signals.csv`, `signals.coverage.csv` (une ligne par séance NYSE avec J, modèle, source, effectif et motif éventuel), et `signals.report.json` (résumé et empreintes des sources). Le mode annuel consigne les dates indisponibles sans en faire des signaux et réussit si des séances sont archivées sans erreur d'exécution. Les modes `--targets` et `--start/--end` continuent de signaler un refus avec un code non nul.

`--include-recent` réutilise les snapshots déjà présents dans `reports/step6_final/prospective/snapshot_*`. Il ne télécharge rien et ne fusionne pas des historiques dont les bases d'ajustement peuvent différer. Pour chaque cible, il choisit une source indépendante avec les indicateurs complets à J et, en priorité, les cours cibles disponibles. Les sources principales restent prioritaires lorsque les couvertures sont identiques.

Au contrôle du 07/12/2026, les 251 séances NYSE de 2026 se répartissent ainsi :

- **234 séances admissibles**, du **02/01 au 07/12**, avec 100 actions par séance. Le 01/01 est fermé ; pour la cible du 02/01, J est le 31/12/2025.
- **233 séances avec résultats**, jusqu'au **04/12**, soit 23 300 résultats. La cible du **07/12** conserve 100 signaux en attente : ses cours ne sont pas dans les snapshots locaux, même après sa clôture.
- **219 séances** utilisent le modèle d'évaluation (dernière cible d'entraînement : 14/11/2025) ; **15 séances**, à partir du 16/11/2026, utilisent le modèle final (dernière cible d'entraînement : 13/11/2026).
- Les sources principales couvrent **228 cibles** jusqu'au 27/11 ; le snapshot du 04/12 étend la couverture aux **30/11, 01/12, 02/12, 03/12, 04/12 et 07/12**.
- Les **17 cibles indisponibles** sont les 08–11, 14–18, 21–24 et 28–31 décembre. Pour le 08/12, les cours et indices de J=07/12 manquent ; pour les suivantes, J n'est pas encore clôturée au moment du contrôle. Chaque motif figure dans le rapport. Les jours fermés ne sont pas comptés comme des données manquantes.

Dans Streamlit, cliquer **Charger l’historique 2026** (réinitialise les anciens filtres de la session), ou choisir **Historique 2026** dans **Archives**, puis :

1. **Une séance** → sélectionner par exemple **02/01/2026**.
2. **Plusieurs séances** → choisir les dates souhaitées ; laisser la liste vide affiche toutes les dates archivées sélectionnées.
3. **Plage de dates** → saisir par exemple **01/01/2026–31/01/2026** ; seuls les jours NYSE entrent dans la comparaison.
4. Pour un refus explicite, **Une séance → Rechercher une date non archivée → 08/12/2026** ; pour une attente, choisir **07/12/2026**.

Les synthèses distinguent toujours les modèles d'évaluation/final et les types historique/prospectif. Cette archive est une reconstruction rétrospective à partir des cours ajustés disponibles au moment du rejeu.

## Accueil récent et rejeu explicite

Après le lancement avec `runtime_recent.json`, l’application ouvre **Prévisions → Données récentes**. Le mode **Rejeu historique** de l’accueil utilise le profil local de novembre `reports/step6_final/runtime_demo.json`, dont les chemins absolus doivent être adaptés à la machine. La vue **Prévisions vs résultats observés** donne directement accès à l’archive 2026 fournie avec le dépôt.

L'accueil récent lit les sources locales et les snapshots prospectifs déjà présents, retient la dernière séance clôturée avec des cours, puis consulte les prévisions prospectives archivées. Il ne télécharge rien, ne calcule aucune nouvelle prévision et ne modifie pas les archives. La **date des cours**, la **date J des données du signal** et la **cible J+1 du signal archivé** sont affichées séparément. Une prévision ancienne n'est jamais présentée comme celle de la prochaine séance si elle ne la concerne pas.

Au contrôle avec les fichiers locaux disponibles : cours du **04/12/2026**, bandeau comparé au **03/12**, prévision archivée de J=04/12 pour le **07/12**. Les cours du 07/12 ne sont pas présents localement ; l'accueil indique **Cours de clôture en attente**, puis **Prévision pas encore publiée** pour le **08/12**. Il conserve la dernière prévision avec sa vraie date cible.

Le bandeau calcule exactement `100 × (clôture ajustée récente / clôture ajustée de la séance NYSE précédente − 1)`. Pour un lundi 07/12, la référence est le vendredi 04/12. Si une des clôtures manque, la variation est **Indisponible**, sans reprendre une séance plus ancienne. Le compteur **Actions en hausse** utilise les mêmes variations et son dénominateur compte seulement les comparaisons disponibles. Quand la date des cours diffère de J, le tableau distingue la clôture récente de la clôture utilisée à J ; la fiche reste limitée aux données de son signal.

Le message bleu de profil et l'empreinte en en-tête sont supprimés. Le statut **Rejeu historique** est une mention discrète près des dates. Le SHA-256 figure dans **Traçabilité** et dans les exports. **Exactitude au test** est rangée dans **Performance historique**, avec sa limite exploratoire.

La vue **Rejeu hors échantillon** de l'expérience de l'étape 5 utilise son dataset et ses prix historiques figés, même avec le profil récent. Les prévisions, fiches et exports de la période antérieure au snapshot récent restent donc consultables avec leurs cours et résultats.

