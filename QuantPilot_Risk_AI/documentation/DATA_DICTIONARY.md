# QuantPilot Risk AI V2.0 — dictionnaire des données

Toutes les features sont calculées à la clôture de la date J, par ticker, sans rang inter-actions. Les fenêtres utilisent des séances consécutives du calendrier fourni par `market.parquet`. Une séance manquante pour un titre interrompt son historique : les rendements et fenêtres qui traverseraient ce trou restent indisponibles, sans remplissage des cours. Les rendements de prix et de marché sont logarithmiques. Les volatilités annualisées sont multipliées par `sqrt(252)`. Les amplitudes de features sont des ratios (par exemple 0,02 = 2 %); la cible est exprimée en pourcentage.

| Feature | Formule | Unité / fenêtre |
|---|---|---|
| RV5 | écart-type échantillon des log-rendements quotidiens × √252 | annualisée, 5 séances |
| RV10 | idem | annualisée, 10 séances |
| RV20 | idem | annualisée, 20 séances |
| RV60 | idem | annualisée, 60 séances |
| RV5_RV20 | RV5 / RV20 | ratio sans unité |
| DailyRange | (High_J − Low_J) / Close_J | ratio, séance J |
| Range5 | moyenne de DailyRange sur J et 4 séances antérieures | ratio, 5 séances |
| ATR14Normalized | moyenne 14 séances de True Range / Close_J; TR=max(High−Low, |High−Close précédent|, |Low−Close précédent|) | ratio, 14 séances |
| BollingerWidth20 | 4 × écart-type population de Close sur 20 / moyenne de Close sur 20 | ratio, 20 séances (bandes ±2σ) |
| Return1 | ln(Close_J / Close_J−1) | log-rendement, 1 séance |
| Return5 | ln(Close_J / Close_J−5) | log-rendement, 5 séances |
| Return20 | ln(Close_J / Close_J−20) | log-rendement, 20 séances |
| MaxAbsReturn5 | maximum de la valeur absolue des log-rendements journaliers | log-rendement absolu, 5 séances |
| DownsideVol20 | √moyenne(min(log-rendement,0)²) × √252 | annualisée, 20 séances |
| Drawdown20 | Close_J / maximum du Close sur les 20 séances finissant en J − 1 | ratio signé, 20 séances |
| RelativeVolume20 | Volume_J / moyenne Volume sur 20 séances finissant en J | ratio sans unité |
| VolumeChange5 | ln(Volume_J / Volume_J−5) | log-variation, 5 séances |
| Gap | ln(Open_J / Close_J−1) | log-rendement overnight |
| SP500Return5 | ln(SP500_J / SP500_J−5) | log-rendement, 5 séances |
| SP500Vol20 | écart-type échantillon des log-rendements SP500 × √252 | annualisée, 20 séances |
| VIX | niveau VIX à la date J | points d’indice |
| VIXChange5 | ln(VIX_J / VIX_J−5) | log-variation, 5 séances |

Les fenêtres roulantes exigent toute leur profondeur; les valeurs infinies sont manquantes. RV60 exige 60 rendements, donc 61 cours consécutifs. Après un trou, les 60 premières observations de la nouvelle séquence ne peuvent donc pas satisfaire les 22 features. Les fenêtres plus courtes redeviennent disponibles dès qu'elles ont leur propre profondeur; le True Range exige aussi la clôture précédente. Une observation entre dans le dataset si ses 22 features sont finies. Les observations restent disponibles pour l’inférence même si la cible future manque.

## Cible et labels

`target_date` est la date de séance suivante issue des dates ordonnées de `market.parquet`, jamais un jour civil. `amplitude_next = 100 × (High_target − Low_target) / Close_target`, en pourcentage. La cible manque si les OHLC de cette action ne sont pas disponibles à cette prochaine séance.

Pour chaque pli uniquement, `q = np.quantile(train.amplitude_next, 2/3)`. Le label est `1` si `amplitude_next >= q`, sinon `0`. Le même `q` est gelé pour la validation/test du pli. Aucun label global n’est écrit dans le dataset puisque le seuil dépend du train.

## Colonnes du dataset dérivé

`date`, `ticker`, les 22 features ordonnées définies dans `risk_ai/config.py`, `target_date`, `high_next`, `low_next`, `close_next`, `amplitude_next`. Les fichiers sources ne sont jamais réécrits.

## Contrat de signal archivé

Les dates de séance sont sans heure ni fuseau; les horodatages réels et les bornes de séance sont en UTC avec fuseau. Le calendrier de prévision est XNYS, ou une grille explicite `date/open/close` complète sur sa période. Il ne dépend pas de la présence de cours à J+1.

| Champ | Signification |
|---|---|
| `date`, `signal_date` | Date J des features; `date` reste l'alias utilisé par le dashboard. |
| `target_date` | Prochaine séance du calendrier, week-ends et jours fériés exclus. |
| `ticker` | Symbole de l'action. |
| `predicted_class`, `high_amplitude_score` | Classe 0/1 et score estimé non calibré de la classe élevée. |
| `amplitude_threshold_q` | Seuil d'amplitude en pourcentage, figé dans le modèle. |
| `decision_threshold` | Seuil appliqué au score, distinct de q. |
| `model_name`, `model_version`, `model_sha256` | Identité et empreinte SHA-256 des octets du fichier modèle chargé. |
| `features_sha256` | Empreinte des 22 valeurs ordonnées, pour contrôler les reprises. |
| `signal_kind` | `prospective` ou `historical_replay`. |
| `generated_at_utc`, `archived_at_utc` | Instants réels de génération et d'archivage, conservés lors des reprises. |
| `signal_close_at_utc`, `target_open_at_utc`, `target_close_at_utc` | Bornes du calendrier utilisées pour les contrôles temporels. |
| `signal_id` | Identifiant déterministe de J, J+1, ticker, type et empreinte du modèle. |

Les résultats sont enregistrés séparément par `signal_id`. La lecture combinée ajoute `result_status` (`pending`/`observed`), `observed_high`, `observed_low`, `observed_close`, `observed_amplitude`, `observed_class` et `observed_at_utc`. `observed_class` compare l'amplitude au `q` du signal, jamais à un seuil provenant d'un modèle plus récent. Les anciennes colonnes des exports restent disponibles.

