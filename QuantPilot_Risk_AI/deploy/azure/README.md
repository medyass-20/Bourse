# QuantAmplitude sur Ubuntu 24.04 x64

Cette configuration reproduit les adaptations de la version Azure validée sur la base
`351c20e2d9d03dab3ffcebf3d83045b1d4e4058e`. Le lancement local de `app.py` reste indépendant.

## Première installation sur une VM dédiée

Faire pointer le nom DNS public vers la VM et ouvrir les ports TCP 80 et 443.
Le script installe Caddy et remplace son fichier de configuration. Remplacer le domaine
d’exemple par celui de la nouvelle VM. Exécuter depuis la branche publiée.

```bash
sudo apt-get update
sudo apt-get install -y git
git clone --branch QPAI --single-branch https://github.com/medyass-20/Bourse.git
cd Bourse
sudo bash QuantPilot_Risk_AI/deploy/azure/ops/bootstrap demo.example.org
systemctl list-timers --all quantamplitude-cycle.timer
sudo journalctl -u quantamplitude-streamlit.service -n 20 --no-pager
```

`bootstrap` refuse de réinstaller une instance existante. Il copie les scripts dans
`/opt/quantamplitude/ops`, installe les unités et adapte le domaine de Caddy.
`release` vérifie que le commit correspond à la tête de QPAI avant une nouvelle
installation. Il prépare Python 3.11.5, applique le verrou du manifeste, restitue
les fins de ligne nécessaires à sa vérification et contrôle les 100 scores de référence.
Caddy relaie HTTPS vers Streamlit sur le port local 8501.

## Fonctionnement

- `serve.py` construit le profil depuis `reports/qpai-local-followup/runtime_daily.json`.
  `prepare_dashboard.py` applique `comparison_overlay.py` puis `live_view.py` à une
  copie de `app.py`. Le dashboard et le profil générés sont dans
  `/run/quantamplitude-streamlit/`. `session_banner.py` utilise la clôture NYSE.
- `nyse_schedule.py` programme les 90 prochaines clôtures XNYS en UTC, séances
  écourtées comprises. Après chaque passage réussi, `quantamplitude-plan.service`
  recalcule le timer. Une tentative supplémentaire est prévue toutes les cinq
  minutes tant que des données restent à confirmer ou des résultats à compléter.
- `run-cycle` active `--confirm-quotes` et utilise Yahoo Finance. Deux créneaux consécutifs
  doivent fournir les mêmes OHLCV ajustés des 100 actions, le S&P 500 et le VIX
  de J. Une anomalie remet la confirmation à zéro. Le fichier `daily_status.json`
  conserve l’empreinte du relevé et le nombre de confirmations entre les passages.
  À l’ouverture de J+1, la publication est manquée et seuls les résultats valides
  sont complétés. Une erreur technique demeure visible dans le journal systemd.
- `cycle-entry.py` corrige uniquement la barre Yahoo identifiée de DE du
  14 décembre 2026. Son maximum confirmé sur les 78 barres de cinq minutes
  était 636,50. La clôture et le volume sont conservés. La validation standard
  reste active pour les autres anomalies.
- Les données persistantes résident dans `/var/lib/quantamplitude/`, sous
  `cycle/` et `history/`. Une nouvelle installation initialise uniquement les
  archives absentes avec les références déjà versionnées. Pour retrouver les
  vrais lots ultérieurs et leurs horodatages, restaurer séparément une sauvegarde
  cohérente des données avant le démarrage du timer. Ne jamais les recréer par rejeu.

## Anomalies et rattrapage

Le service récupère un nouveau relevé à la clôture officielle, puis à chaque
créneau de cinq minutes si nécessaire. Pour publier, il exige 100 actions
distinctes avec des prix cohérents et un volume positif à J, les deux indices
et 100 lignes complètes pour les 22 indicateurs. La validation inclut les 61
dernières séances NYSE consécutives nécessaires à RV60. Si une anomalie
plus ancienne invalide la fenêtre de 210 jours, le calcul peut utiliser les
61 séances validées. Aucun cours manquant n’est interpolé. Une lacune dans
cette période empêche la publication jusqu’à sa résolution.

Les résultats sont indépendants du lot suivant. Avant l’ouverture, chaque
action valide sur deux relevés consécutifs peut recevoir son résultat même
si un autre titre ou un indice manque. À compter de l’ouverture, un cours
Yahoo valide suffit au rattrapage historique. Le seuil q et le signal
d’origine sont conservés. Une publication manquée n’est jamais antidatée.
La clôture suivante démarre une nouvelle fenêtre de publication.

Le bandeau affiche le motif, la dernière cible disponible et la prochaine
tentative lue dans systemd. Si le timer est inaccessible, il le précise.
Le répertoire persistant `cycle/cycle_history/` contient un journal JSONL
par cible de prévision, avec les dates, le statut, les anomalies et les
sources des résultats par date et symbole. Pour une publication, `primary`
désigne la source des actions, `replacements` les exceptions à J, `indices`
les deux fournisseurs d’indices et `index_closes` leurs niveaux. Les OHLCV
restent dans le relevé associé. La correction DE documentée ci-dessus
reste limitée à la barre Yahoo identifiée. Sauvegarder le répertoire
`cycle/` complet avec l’archive et ces journaux.

### Secours désactivé en production

L’historique public Nasdaq testé ne fournissait pas le 15 décembre 2026
pour les quatre titres concernés au contrôle du 16 à 00 h 47 UTC.
Sa couverture des ajustements et des deux indices est insuffisante pour
une bascule générale. Le service ne configure aucun adaptateur secondaire.

Pour qualifier un adaptateur, vérifier sur plusieurs clôtures sa disponibilité
avant l’ouverture et les ajustements pour dividendes et fractionnements,
ainsi que l’effet sur le modèle. Le point d’injection Python `backup` est
réservé aux essais isolés. Il cible uniquement les actions absentes ou
incohérentes de J, jamais les indices. Le contrat `basis` doit correspondre
aux prix ajustés Yahoo et au volume corrigé des fractionnements.
L’adaptateur doit en vérifier les facteurs avant de retourner les données.
Une barre complète par symbole et date est requise. Si Yahoo fournit
une clôture, l’écart accepté est au plus un cent. Les doublons sont refusés.
Un changement de source ou de valeur recommence la confirmation.
Les tests utilisent un fournisseur simulé dont la provenance est explicite.

### Reprise après une séance manquée

Le changement de séance est déterminé par XNYS, indépendamment des résultats
encore en attente. Si le service précédent se termine après une nouvelle
clôture, le planificateur réarme le créneau de cinq minutes suivant.
Pendant la nouvelle fenêtre, si l’historique Yahoo contient des trous ou
des lignes invalides dans les 60 séances précédant J, le cycle redemande
les seuls symboles concernés depuis la première date en défaut, avec
la même date de fin et la même base d’ajustement. Seules des barres
complètes validées à la date exacte sont acceptées. Le journal conserve
les paires date/action et l’empreinte des données récupérées.
Les deux indices sont redemandés ensemble sur la fenêtre de 61 séances
en cas de lacune. Les nouvelles valeurs doivent être stables sur deux
passages avant publication. Un résultat historique valide peut être
rattaché immédiatement à son signal, sans créer de prévision rétroactive.
Si la nouvelle requête ne retrouve toujours pas un cours indispensable,
le cycle reste en attente. Aucune valeur n’est inventée.

### Vérification indépendante de la disponibilité

`ops/check_eod.py` utilise uniquement les trois actions de l’univers
accessibles avec la clé publique de démonstration EODHD (AAPL, MSFT, TSLA).
L’outil vérifie la séance et les prix ajustés avec le rapport entre
clôture ajustée et clôture brute. Il conserve le volume déjà corrigé des
fractionnements. Il écrit uniquement sur la sortie standard les horaires,
les symboles valides, une empreinte et les éventuelles erreurs.
Aucun cours n’est transmis au dashboard ou au cycle. Un historique téléchargé
après coup ne suffit pas à prouver la disponibilité avant l’ouverture.
Comparer les observations horodatées de plusieurs séances à leur échéance
avec deux empreintes identiques à cinq minutes d’intervalle. La couverture
des autres titres, les droits d’affichage et les deux indices restent à valider.

## Contrôles et mises à jour

Dans une copie de travail jetable avec les dépendances de `ops/release`,
depuis la racine du dépôt, utiliser les commandes suivantes. La première
peut modifier les fins de ligne de fichiers vérifiés par le manifeste.

```bash
ops=QuantPilot_Risk_AI/deploy/azure/ops
python "$ops/model_files.py"
python "$ops/verify_model.py"
PYTHONPATH="$PWD:$PWD/QuantPilot_Risk_AI" python -m pytest -q QuantPilot_Risk_AI/deploy/azure
```

Pour une mise à jour de l’application seule, vérifier le nouveau commit publié
et la compatibilité des adaptations avec `app.py` avant de lancer sur la VM
`sudo /opt/quantamplitude/ops/release <SHA-complet>`. Cette commande bascule
`current` et redémarre Streamlit si le service est activé. Elle laisse le timer et
les archives en place. Le même script accepte le SHA d’une version déjà validée
sur le disque pour revenir en arrière. Les scripts dans `/opt/quantamplitude/ops`,
Caddy et les unités systemd sont installés séparément et ne changent pas lors de
cette bascule. Pour une modification de ces fichiers, comparer et sauvegarder
les versions installées avant toute intervention.
