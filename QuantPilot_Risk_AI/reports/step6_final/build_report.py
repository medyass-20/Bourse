"""Build the final offline HTML report and evidence matrix from measured artifacts."""
import base64
import csv
import hashlib
from html import escape
import importlib.metadata as md
import json
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
ROOT = PROJECT.parent
sys.path.insert(0, str(PROJECT))
sys.path.append(str(PROJECT / ".pytest_cache/test_dependencies"))
import pandas as pd
from risk_ai.presentation import read_archive

prep = PROJECT / "experiments/step5_preparation"
manifest = json.loads((prep / "manifest.json").read_text())
run = prep / manifest["run_directory"]
bilan = json.loads((run / "bilan_step5.json").read_text())
meta = json.loads((run / "models/latest.json").read_text())
old_meta = json.loads((PROJECT / "models/latest.json").read_text())
status = json.loads((HERE / "prospective/status.json").read_text())
signals = read_archive(HERE / "prospective/signals.sqlite3")
real = signals[signals.signal_kind.eq("prospective")]
observed = real[real.result_status.eq("observed")]
assert real.generated_at_utc.lt(real.target_open_at_utc).all()
assert real.archived_at_utc.lt(real.target_open_at_utc).all()
assert set(real.model_sha256) == {meta["model_sha256"]}
protected = json.loads((PROJECT / ".pytest_cache/step6/before.json").read_text())
changed = [name for name, sha in protected.items() if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != sha]
assert set(changed) <= {"QuantPilot_Risk_AI/app.py"}, changed
root_xml = ET.parse(HERE / "recette_tests.xml").getroot()
suites = list(root_xml) if root_xml.tag == "testsuites" else [root_xml]
xml_counts = {k: sum(int(s.attrib.get(k, 0)) for s in suites) for k in ["tests", "failures", "errors", "skipped"]}
assert xml_counts["failures"] == xml_counts["errors"] == xml_counts["skipped"] == 0
test = pd.read_csv(run / "test_metrics.csv").set_index("model")

matrix = [
    ("F01", "Import et validation", "Validé", "test_input_quality.py; snapshot Yahoo séparé, 100 titres admissibles"),
    ("F02", "22 indicateurs et cible J+1", "Validé", "test_acceptance_f01_f08.py; causalité avec le modèle gelé; fenêtres consécutives"),
    ("F03", "Entraînement et comparaison", "Validé sur historique exploratoire", "Étape 5 exécutée localement sous verrou; metrics_by_fold.csv et validation_summary.csv"),
    ("F04", "Prévision prochaine séance", "Validé; lot réel émis", "100 signaux prospectifs du 04/12 pour le 07/12; génération et archivage avant ouverture"),
    ("F05", "Tableau de bord", "Validé", "AppTest, Chrome réel, filtres, score classe élevée et SHA du modèle chargé"),
    ("F06", "Fiche action", "Validé", "Captures MSFT, dates, q, seuil de score, historique limité à J et traçabilité"),
    ("F07", "Résultat observé", "Mécanisme validé; résultat réel en attente", "Tests après clôture + cours disponibles; 0 séance prospective réelle observée actuellement"),
    ("F08", "Archivage et exports", "Validé", "SQLite immuable, tests des exports courant/archive/test; SHA latest et evaluation distincts"),
]
with (HERE / "matrice_F01_F08.csv").open("w", encoding="utf-8", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["exigence", "objet", "statut", "preuve"])
    writer.writerows(matrix)

commands = {
    "Installer les dépendances en respectant le verrou d’entraînement": "python -m pip install -r QuantPilot_Risk_AI/requirements.txt -c QuantPilot_Risk_AI/experiments/step5_preparation/requirements-training.lock.txt",
    "Vérifier le snapshot et l’environnement": "python -m QuantPilot_Risk_AI.risk_ai.step5_preparation",
    "Lancer la démo historique isolée": "python QuantPilot_Risk_AI/reports/step6_final/launch_app.py --profile QuantPilot_Risk_AI/reports/step6_final/runtime_demo.json --port 8516",
    "Lancer le tableau prospectif": "python QuantPilot_Risk_AI/reports/step6_final/launch_app.py --profile QuantPilot_Risk_AI/reports/step6_final/runtime_prospective.json --port 8517",
    "Reproduire le rejeu et son export sans réécrire les signaux": "python QuantPilot_Risk_AI/reports/step6_final/replay_demo.py",
    "Associer les résultats après le 07/12/2026 à 21 h UTC et publication des cours": "python QuantPilot_Risk_AI/reports/step6_final/monitor.py --refresh-outcomes",
    "Relancer la recette complète": "python -c \"import sys,pytest; sys.path.insert(0,'QuantPilot_Risk_AI'); sys.path.append('QuantPilot_Risk_AI/.pytest_cache/test_dependencies'); raise SystemExit(pytest.main(['tests','QuantPilot_Risk_AI/tests','-q']))\"",
    "Revenir au modèle original sans profil": "Remove-Item Env:QUANTPILOT_RUNTIME_CONFIG -ErrorAction SilentlyContinue\npython -m streamlit run QuantPilot_Risk_AI/app.py --server.port 8518",
}
summary = {"stage": "step_6_final_acceptance", "checked_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
    "new_model_sha256": meta["model_sha256"], "old_model_sha256": old_meta["model_sha256"],
    "configuration": "Process-scoped QUANTPILOT_RUNTIME_CONFIG; original model files and default config unchanged",
    "test_results_junit": xml_counts, "pytest_top_level_tests": 114, "pytest_subtests": 121,
    "historical_metrics": test.reset_index().to_dict("records"), "historical_criteria": bilan["historical_criteria"],
    "prospective": {"real_signals": len(real), "target_sessions_issued": int(real.target_date.nunique()),
        "sessions_really_observed": int(observed.target_date.nunique()), "signals_with_observed_result": len(observed),
        "signal_date": str(real.signal_date.min().date()), "target_date": str(real.target_date.min().date()),
        "generated_at_utc": real.generated_at_utc.min().isoformat(), "archived_at_utc": real.archived_at_utc.max().isoformat(),
        "target_open_at_utc": real.target_open_at_utc.min().isoformat(), "target_close_at_utc": real.target_close_at_utc.min().isoformat(),
        "all_generated_and_archived_before_open": True, "status": "pending" if len(observed) < len(real) else "observed"},
    "demo": {"signal_kind": "historical_replay", "signal_date": "2026-11-20", "target_date": "2026-11-23", "counts_as_prospective": False},
    "versions": {**manifest["environment"], "runtime_observed": {name: md.version(name) for name in ["streamlit", "plotly", "yfinance"]}},
    "protected_existing_files_unchanged": len(protected) - len(changed), "expected_app_configuration_change": changed,
    "matrix": [dict(zip(["requirement", "description", "status", "evidence"], row)) for row in matrix],
    "commands": commands, "limitations": ["Snapshot reconstruit, original immuable du pilote indisponible",
        "Test historique déjà consulté : comparaison exploratoire, sans confirmation prospective indépendante",
        "Rappel de la classe élevée inférieur à celui de la persistance",
        "0 séance prospective réellement observée à la date du rapport; le lot de 100 titres concerne une seule séance",
        "Les simulations de clôture des tests et les rejeux de démonstration ne sont pas comptés comme observations prospectives"]}
(HERE / "bilan_final.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

def table(headers, rows):
    return '<table><thead><tr>' + ''.join(f'<th>{escape(str(h))}</th>' for h in headers) + '</tr></thead><tbody>' + ''.join(
        '<tr>' + ''.join(f'<td>{escape(str(v))}</td>' for v in row) + '</tr>' for row in rows) + '</tbody></table>'


def figure(name, caption):
    encoded = base64.b64encode((HERE / "captures" / name).read_bytes()).decode()
    return f'<figure><img src="data:image/png;base64,{encoded}" alt="{escape(caption)}"><figcaption>{escape(caption)}</figcaption></figure>'


selected, persistence = test.loc["hist_gradient_boosting"], test.loc["persistence"]
metric_rows = []
for label, key, pilot in [("Accuracy", "accuracy", "71,82 %"), ("F1 macro", "f1_macro", "71,74 %"),
    ("Balanced accuracy", "balanced_accuracy", "72,05 %"), ("Précision classe élevée", "precision_class_1", "77,11 %"),
    ("Rappel classe élevée", "recall_class_1", "64,39 %")]:
    metric_rows.append([label, f'{selected[key]:.2%}', f'{persistence[key]:.2%}', pilot])
metric_rows.append(["AUC", f'{selected.roc_auc:.4f}', f'{persistence.roc_auc:.4f}', "Non indiquée"])
html = '''<!doctype html><html lang="fr"><meta charset="utf-8"><title>QuantPilot Risk AI — Recette finale</title>
<style>body{font:16px/1.6 Segoe UI,Arial,sans-serif;color:#172b35;background:#f3f7f8;margin:0}main{max-width:1120px;margin:auto;padding:40px}h1{font-size:34px}h2{margin-top:42px;border-bottom:2px solid #00a88f;padding-bottom:8px}h3{margin-top:25px}.card{padding:20px;background:#fff;border-radius:12px;border:1px solid #dbe5e9}.pending{background:#fff6d9;padding:18px;border-left:5px solid #c89100}code,pre{font-family:Consolas,monospace;overflow-wrap:anywhere}pre{padding:16px;background:#e8eff1;white-space:pre-wrap;font-size:13px}table{border-collapse:collapse;width:100%;background:white;margin:18px 0}th,td{text-align:left;border:1px solid #d3dfe3;padding:10px;vertical-align:top}th{background:#dcefea}figure{margin:24px 0}img{width:100%;height:auto;border-radius:8px}figcaption{color:#52626a;font-size:14px}a{color:#007d6b}@media print{body{background:#fff}main{padding:10px}h2{break-after:avoid}figure,table{break-inside:avoid}pre{font-size:10px}}</style><main>'''
html += '<h1>QuantPilot Risk AI — Recette finale</h1><p>Étape 6 · exécution locale sur CPU · 7 décembre 2026</p>'
html += '<div class="card"><strong>Recette technique validée. Critères historiques atteints. Confirmation prospective en attente.</strong><p>La configuration de recette charge le modèle final de l’étape 5. Les modèles antérieurs et archives existantes sont conservés.</p><p>SHA-256 du nouveau modèle : <code>' + meta['model_sha256'] + '</code></p></div>'
html += '<h2>1. Résultats historiques et portée scientifique</h2>' + table(["Métrique", "Modèle recalculé", "Persistance recalculée", "Pilote CDC"], metric_rows)
html += '<p>Test : 24 900 observations, 249 séances et 100 actions. Accuracy ≥ 70 % et F1 macro supérieur à la persistance : <strong>oui</strong>. Le rappel de la classe élevée reste plus faible : 64,78 % contre 68,14 %, avec 4 516 faux négatifs. Matrice : [[9 593, 2 486], [4 516, 8 305]].</p>'
html += '<p>Le modèle est sélectionné par F1 macro sur les quatre plis, pondéré par le nombre de lignes de validation : 24 849, 24 750, 24 950 et 24 900. Paramètres figés avant test : 120 itérations, 15 feuilles, minimum 80 observations par feuille, learning rate 0,08, L2=2, seed=42. Aucun réglage sur le test n’a été effectué.</p>'
html += '<p>Le snapshot est une reconstruction corrigée arrêtée au 13/11/2026 : 263 349 lignes admissibles et 263 248 cibles, dont 238 248 lignes pour le train pré-test. L’original immuable du pilote n’est pas disponible. Le test historique avait déjà été consulté : ces résultats sont <strong>exploratoires</strong>.</p>'
html += '<h2>2. Suivi prospectif réel</h2><div class="pending"><strong>' + str(len(real)) + ' signaux réels archivés ; ' + str(int(observed.target_date.nunique())) + ' séance prospective réellement observée.</strong><p>Le résultat de la séance du 07/12/2026 reste attendu après sa clôture à 21 h UTC et disponibilité des OHLC. Les 100 titres correspondent à une seule séance cible, pas à 100 séances.</p></div>'
html += table(["Élément", "Preuve"], [["Données J", str(real.signal_date.min().date())], ["Cible J+1", str(real.target_date.min().date())],
    ["Génération réelle UTC", real.generated_at_utc.min().isoformat()], ["Dernier archivage UTC", real.archived_at_utc.max().isoformat()],
    ["Ouverture cible UTC", real.target_open_at_utc.min().isoformat()], ["Clôture cible UTC", real.target_close_at_utc.min().isoformat()],
    ["Cours", "Yahoo Finance / yfinance, snapshot séparé, 100 actions admissibles"], ["Seuil q enregistré", f'{real.amplitude_threshold_q.iloc[0]:.8f} %'],
    ["Résultat actuel", f'{len(observed)} résultat(s) observé(s), {len(real)-len(observed)} en attente']])
html += '<p>La commande de reprise ne calcule un résultat qu’après clôture et présence des OHLC du titre. Elle compare l’amplitude au q du signal, sans charger un autre modèle ni exiger un VIX nouvellement publié. Les résultats sont enregistrés dans une table séparée, sans écraser les signaux.</p>'
html += '<h2>3. Matrice F01–F08 et preuves</h2>' + table(["Exigence", "Objet", "État", "Preuve"], matrix)
html += f'<p>Recette complète : <strong>114 tests réussis et 121 sous-cas</strong>, aucune erreur ni test ignoré. Connexion Chrome réelle et tests Streamlit AppTest. Les exports courant et archives identifient latest par son SHA ; l’export du test historique identifie le modèle evaluation distinct. Les anciennes métadonnées absentes ne sont pas inventées.</p>'
html += '<h2>4. Captures de démonstration</h2><p><strong>Les captures suivantes sont des rejeux historiques du 20/11/2026 vers le 23/11/2026.</strong> Elles ne constituent pas des observations prospectives. Elles utilisent le nouveau modèle, avec sa véritable empreinte.</p>'
html += figure('dashboard_nouveau_modele.png', 'Dashboard réel : nouveau modèle, SHA-256 visible, données J et cible J+1, statut Rejeu historique.')
html += figure('fiche_msft_rejeu.png', 'Fiche MSFT en rejeu : score de classe élevée non calibré, seuils distincts, historique limité à J et absence de prévision directionnelle.')
html += figure('tracabilite_sha256.png', 'Traçabilité : horodatages réels du rejeu, SHA-256 du modèle utilisé et identifiant du signal.')
html += '<h2>5. Reproduire la démo et reprendre les résultats</h2><p>Commandes depuis la racine Bourse. Les profils sont limités au processus lancé ; aucun modèle n’est copié sur l’ancien.</p>'
for label, command in commands.items():
    html += '<h3>' + escape(label) + '</h3><pre>' + escape(command) + '</pre>'
html += '<p>Après lancement : ouvrir http://127.0.0.1:8516 pour le rejeu, ou http://127.0.0.1:8517 pour le suivi prospectif. Tester les filtres puis choisir MSFT dans la fiche. Le profil de démo affiche explicitement son statut historique.</p>'
html += '<h2>6. Environnement, préservation et attente</h2>' + table(["Composant", "Version verrouillée / constatée"], [["Python", manifest['environment']['python']], *manifest['environment']['packages'].items(), *summary['versions']['runtime_observed'].items()])
html += '<p>L’étape 5 a été exécutée localement avec les versions du verrou, après précontrôle désactivant l’entraînement. Aucun runtime Colab n’était accessible. Les captures sont prises sur la véritable application locale.</p>'
html += f'<p>{len(protected)-len(changed)} fichiers préexistants protégés inchangés, dont toutes les données d’origine, les modèles et les archives antérieures. app.py reçoit uniquement la configuration optionnelle et l’identification du modèle des rapports ; supprimer le profil rétablit les chemins d’origine.</p>'
html += '<p><strong>En attente :</strong> la réalisation de la séance du 7 décembre et ses cours complets. Un seul lot prospectif émis ne démontre pas une généralisation. Poursuivre les nouvelles séances et publier leur bilan séparément du test historique.</p>'
html += '</main></html>'
(HERE / "rapport_final.html").write_text(html, encoding="utf-8")
print(json.dumps({"report": str(HERE / "rapport_final.html"), "real_signals": len(real),
    "prospective_sessions_observed": int(observed.target_date.nunique()), "old_files_unchanged": len(protected)-len(changed), "junit": xml_counts}, indent=2))
