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

## Contrôles et mises à jour

Dans une copie de travail jetable avec les dépendances de `ops/release`,
depuis la racine du dépôt, utiliser les commandes suivantes. La première
peut modifier les fins de ligne de fichiers vérifiés par le manifeste.

```bash
ops=QuantPilot_Risk_AI/deploy/azure/ops
python "$ops/model_files.py"
python "$ops/verify_model.py"
PYTHONPATH="$PWD:$PWD/QuantPilot_Risk_AI" python -m pytest -q QuantPilot_Risk_AI/deploy/azure/test_azure.py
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
