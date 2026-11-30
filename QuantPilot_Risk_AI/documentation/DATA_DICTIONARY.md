# QuantPilot Risk AI V2.0 — dictionnaire des données

Toutes les features sont calculées à la clôture de la date J, par ticker, sans rang inter-actions. Les fenêtres sont en séances de marché observées. Les rendements de prix et de marché sont logarithmiques. Les volatilités annualisées sont multipliées par `sqrt(252)`. Les amplitudes de features sont des ratios (par exemple 0,02 = 2 %); la cible est exprimée en pourcentage.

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

Les fenêtres roulantes exigent toute leur profondeur; les valeurs infinies sont manquantes. Une observation entre dans le dataset si ses 22 features sont présentes. Les observations restent disponibles pour l’inférence même si la cible future manque.

## Cible et labels

`target_date` est la date de séance suivante issue des dates ordonnées de `market.parquet`, jamais un jour civil. `amplitude_next = 100 × (High_target − Low_target) / Close_target`, en pourcentage. La cible manque si les OHLC de cette action ne sont pas disponibles à cette prochaine séance.

Pour chaque pli uniquement, `q = np.quantile(train.amplitude_next, 2/3)`. Le label est `1` si `amplitude_next >= q`, sinon `0`. Le même `q` est gelé pour la validation/test du pli. Aucun label global n’est écrit dans le dataset puisque le seuil dépend du train.

## Colonnes du dataset dérivé

`date`, `ticker`, les 22 features ordonnées définies dans `risk_ai/config.py`, `target_date`, `high_next`, `low_next`, `close_next`, `amplitude_next`. Les fichiers sources ne sont jamais réécrits.

