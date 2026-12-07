from html import escape

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from risk_ai.config import DATASET_PATH, FEATURES, MODELS_DIR, PRICES_PATH, REPORTS_DIR
from risk_ai.config import REPORTS_DIR as LEGACY_REPORTS_DIR
from risk_ai.inference import load_bundle
from risk_ai.signals import issue_signals
from risk_ai import signals as signal_store
from risk_ai.backtest import replay_archived_predictions
from risk_ai.presentation import (RISK_LABELS, SIGNAL_KINDS, action_history, filter_signals,
                                  legacy_replay_signals, read_archive, signal_table)
from risk_ai.runtime import load_runtime

runtime = load_runtime()
DATASET_PATH, PRICES_PATH = runtime["dataset"], runtime["prices"]
MODELS_DIR, REPORTS_DIR = runtime["models"], runtime["reports"]

st.set_page_config(page_title="QuantPilot Risk AI V2.0", layout="wide", initial_sidebar_state="collapsed")

ACCENT = "#00A88F"

@st.cache_data
def load_data(path, modified_ns):
    frame = pd.read_parquet(path)
    missing = sorted({"date", "ticker", *FEATURES}.difference(frame.columns))
    if missing:
        raise ValueError(f"Colonnes absentes du dataset : {', '.join(missing)}.")
    frame["date"] = pd.to_datetime(frame["date"])
    if frame.empty or frame[["date", "ticker"]].isna().any(axis=None):
        raise ValueError("Le dataset est vide ou contient des dates ou des symboles manquants.")
    if frame.duplicated(["date", "ticker"]).any():
        raise ValueError("Le dataset contient plusieurs lignes pour une même action et séance.")
    return frame


@st.cache_data
def load_market_snapshot(path, modified_ns, signal_date):
    """Read adjusted closes through the model's signal date."""
    prices = pd.read_parquet(path, columns=["date", "ticker", "close"])
    prices["date"] = pd.to_datetime(prices["date"])
    closes = (
        prices.loc[prices.date.le(signal_date)]
        .pivot(index="date", columns="ticker", values="close")
        .sort_index()
        .tail(60)
    )
    if closes.empty or closes.index[-1] != signal_date:
        return pd.DataFrame(columns=["ticker", "close", "change_pct", "trend"]), closes
    current = closes.iloc[-1]
    previous = closes.shift(1).iloc[-1]
    snapshot = pd.DataFrame({
        "close": current,
        "change_pct": current.div(previous.where(previous.gt(0))).sub(1).mul(100),
        "trend": [series.dropna().tolist() for _, series in closes.tail(7).items()],
    })
    return snapshot.dropna(subset=["close"]).reset_index(), closes


def show_ticker_strip(snapshot):
    if snapshot.empty:
        return
    items = []
    for quote in snapshot.itertuples(index=False):
        change = quote.change_pct
        direction = "up" if change > 0 else "down" if change < 0 else "flat"
        change_text = f"{change:+.2f} %" if pd.notna(change) else "—"
        items.append(
            f'<span class="qp-quote"><strong>{escape(str(quote.ticker))}</strong> '
            f'${quote.close:,.2f} <span class="{direction}">({change_text})</span></span>'
        )
    quotes = "".join(items)
    st.html(f"""
    <style>
        .qp-ticker {{background: #1E2229; border: 1px solid #353B44; border-radius: .5rem;
            overflow: hidden; color: #F0F4F8;}}
        .qp-track {{display: flex; width: max-content; animation: qp-scroll {len(items) * 2}s linear infinite;}}
        .qp-group {{display: flex; flex: none;}}
        .qp-quote {{padding: .55rem .85rem; white-space: nowrap; font-size: .82rem;
            font-variant-numeric: tabular-nums;}}
        .qp-quote strong {{margin-right: .35rem;}}
        .qp-quote .up {{color: #00C805;}}
        .qp-quote .down {{color: #FF4B4B;}}
        .qp-quote .flat {{color: #B4BFCC;}}
        .qp-ticker:hover .qp-track {{animation-play-state: paused;}}
        .qp-ticker:focus-within {{overflow-x: auto;}}
        .qp-ticker:focus-within .qp-track {{animation: none;}}
        .qp-ticker:focus-within .qp-repeat {{display: none;}}
        @keyframes qp-scroll {{to {{transform: translateX(-50%);}}}}
        @media (prefers-reduced-motion: reduce) {{
            .qp-ticker {{overflow-x: auto;}}
            .qp-track {{animation: none;}}
            .qp-repeat {{display: none;}}
        }}
    </style>
    <div class="qp-ticker" tabindex="0" role="region" aria-label="Cours de clôture et variation en séance">
        <div class="qp-track">
            <div class="qp-group">{quotes}</div>
            <div class="qp-group qp-repeat" aria-hidden="true">{quotes}</div>
        </div>
    </div>
    """)


def show_header():
    st.title("QuantPilot Risk AI")
    st.caption("Surveillance du risque d’amplitude intrajournalière des actions américaines à la prochaine séance.")
    if runtime["notice"]:
        st.info(runtime["notice"])


@st.cache_data
def read_test_accuracy(path, modified_ns, model_name):
    report = pd.read_csv(path, usecols=["model", "accuracy"])
    accuracy = report.loc[report.model.eq(model_name), "accuracy"]
    return float(accuracy.iloc[0]) if not accuracy.empty else None


def test_accuracy(model_name):
    metrics_file = REPORTS_DIR / "test_metrics.csv"
    try:
        return read_test_accuracy(metrics_file, metrics_file.stat().st_mtime_ns, model_name)
    except (OSError, ValueError):
        return None


def show_metrics(out, snapshot, signal_date, accuracy):
    changes = snapshot["change_pct"].dropna()
    rising = int(changes.gt(0).sum())
    high_risk = int(out.predicted_class.eq(1).sum())
    metrics = [
        ("Actions en hausse", f"{rising} / {len(changes)}" if len(changes) else "—",
         "Actions dont le cours ajusté progresse par rapport à la clôture précédente."),
        ("Amplitude élevée", f"{high_risk} / {len(out)}",
         "Nombre d’actions classées en risque d’amplitude élevée pour la prochaine séance."),
        ("Exactitude au test", f"{accuracy:.1%}" if pd.notna(accuracy) else "—",
         "Part des classes correctement prédites dans le rapport Colab hors échantillon."),
        ("Données utilisées (J)", f"{signal_date:%d/%m/%Y}",
         "Date des données utilisées pour les prévisions affichées."),
        ("Séance cible (J+1)", f"{pd.Timestamp(out.target_date.iloc[0]):%d/%m/%Y}",
         "Séance de marché visée par le signal."),
    ]
    for column, (label, value, help_text) in zip(st.columns(len(metrics)), metrics):
        with column.container(border=True):
            st.metric(label, value, help=help_text)
    st.divider()


def show_signals(shown, snapshot):
    table = signal_table(shown, snapshot)
    st.dataframe(
        table,
        width="stretch",
        hide_index=True,
        height=440,
        column_config={
            "ticker": st.column_config.TextColumn("Ticker", width=74, pinned=True),
            "predicted_label": st.column_config.TextColumn("Signal de risque", width=145),
            "close": st.column_config.NumberColumn("Clôture ajustée utilisée", width=155, format="$%.2f"),
            "high_amplitude_score_pct": st.column_config.ProgressColumn(
                "Score « Amplitude élevée »", width=175, format="%.1f %%", min_value=0, max_value=100, color=ACCENT,
                help="Score non calibré de la classe élevée, quelle que soit la classe prédite."),
            "signal_date": st.column_config.DateColumn("Données utilisées (J)", format="DD/MM/YYYY"),
            "target_date": st.column_config.DateColumn("Séance cible (J+1)", format="DD/MM/YYYY"),
            "signal_status": st.column_config.TextColumn("Statut du signal"),
            "trend": st.column_config.LineChartColumn("7 séances", width=110, color=ACCENT),
        },
    )


def show_information(out, snapshot, signal_date, accuracy):
    close_time = f"{signal_date:%d/%m/%Y} · Clôture NY"
    changes = snapshot.dropna(subset=["change_pct"])
    market_cards = []
    if not changes.empty:
        rising = int(changes.change_pct.gt(0).sum())
        falling = int(changes.change_pct.lt(0).sum())
        market_cards.append((
            "MACRO", "blue", close_time, "Bilan de la séance",
            f"{rising} actions en hausse, {falling} en baisse et {len(changes) - rising - falling} stables.",
            "Le bilan compare les clôtures ajustées des deux dernières séances pour les actions couvertes.",
        ))
    alerts = out.loc[out.predicted_class.eq(1)].nlargest(2, "high_amplitude_score")
    alert_cards = [
        ("ALERTE", "red", close_time, f"{row.ticker} · Amplitude élevée",
         f"Le modèle attribue un score de {row.high_amplitude_score:.1%} à la classe « amplitude élevée ».",
         f"Le seuil d’amplitude du modèle est de {row.amplitude_threshold_q:.2f} % de la clôture de la séance cible.")
        for row in alerts.itertuples(index=False)
    ]
    results = []
    if pd.notna(accuracy):
        results.append((
            "RÉSULTATS", "primary", "Rapport de test Colab", "Évaluation hors échantillon",
            f"{accuracy:.1%} des classes d’amplitude ont été correctement prédites lors du test.",
            "Cette exactitude est issue du test historique archivé pour le modèle sélectionné.",
        ))
    tabs = st.tabs(["Toutes les infos", "Alertes Modèle", "Marché"])
    for tab, cards, empty_text in zip(
        tabs,
        (market_cards + alert_cards + results, alert_cards, market_cards),
        ("Aucune information disponible.", "Aucune alerte d’amplitude élevée.", "Variations de cours indisponibles."),
    ):
        with tab:
            if not cards:
                st.caption(empty_text)
            for badge, color, timestamp, title, summary, analysis in cards:
                with st.container(border=True):
                    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
                        st.badge(badge, color=color)
                        st.caption(timestamp)
                    st.markdown(f"**{title}**")
                    st.write(summary)
                    with st.expander("Lire l’analyse détaillée"):
                        st.write(analysis)


def show_history(data, tickers, closes, signal_date=None):
    if tickers:
        st.subheader("Historique par action")
        choices, indicators = st.columns(2)
        choice = choices.selectbox("Fiche action", tickers)
        labels = {"DailyRange": "Amplitude intrajournalière", "RV20": "Volatilité sur 20 séances",
                  "ATR14Normalized": "ATR 14 normalisé", "VIX": "VIX"}
        if choice in closes.columns and closes[choice].notna().any():
            labels = {"close": "Clôture ajustée ($)", **labels}
        indicator = indicators.selectbox("Indicateur", list(labels), format_func=labels.get)
        history = action_history(data, choice, signal_date if signal_date is not None else data.date.max())
        series = closes[choice] if indicator == "close" else history.set_index("date")[indicator]
        if indicator in {"DailyRange", "RV20", "ATR14Normalized"}:
            series = series.mul(100)
        figure = go.Figure(go.Scatter(x=series.index, y=series, mode="lines", line=dict(color=ACCENT, width=2)))
        figure.update_layout(
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            height=320, margin=dict(l=12, r=12, t=12, b=12), hovermode="x unified",
            yaxis_title=labels[indicator],
        )
        if indicator in {"DailyRange", "RV20", "ATR14Normalized"}:
            figure.update_yaxes(ticksuffix=" %")
        st.plotly_chart(figure, width="stretch")


def line_chart(series, label):
    figure = go.Figure(go.Scatter(x=series.index, y=series, mode="lines", line=dict(color=ACCENT, width=2)))
    figure.update_layout(template="plotly_dark", height=290, margin=dict(l=12, r=12, t=12, b=12),
                         hovermode="x unified", yaxis_title=label)
    st.plotly_chart(figure, width="stretch")


def show_action(data, shown, closes, scope):
    if shown.empty:
        st.info("Aucune action ne correspond aux filtres.")
        return
    choice = st.selectbox("Fiche action", sorted(shown.ticker.unique()), key=f"{scope}_action")
    row = shown.loc[shown.ticker.eq(choice)].iloc[0]
    day, target = pd.Timestamp(row.signal_date), pd.Timestamp(row.target_date)
    history = action_history(data, choice, day)
    st.subheader(f"Fiche action · {choice}")
    st.markdown(f"**Statut : {SIGNAL_KINDS.get(row.signal_kind, row.signal_kind)}**")
    for col, label, value in zip(st.columns(4),
            ["Données utilisées (J)", "Séance cible (J+1)", "Classe prédite", "Score « Amplitude élevée »"],
            [f"{day:%d/%m/%Y}", f"{target:%d/%m/%Y}", RISK_LABELS[int(row.predicted_class)],
             f"{row.high_amplitude_score * 100:.1f} %"]):
        col.metric(label, value)
    quotes = closes[choice].loc[closes.index <= day].dropna() if choice in closes else pd.Series(dtype=float)
    closing = quotes.loc[day] if day in quotes.index else None
    threshold = row.get("decision_threshold")
    for col, label, value in zip(st.columns(3),
            ["Clôture ajustée utilisée", "Seuil d’amplitude q", "Seuil de décision du score"],
            [f"${closing:,.2f}" if closing is not None else "Indisponible",
             f"{row.amplitude_threshold_q:.4f} %",
             f"{threshold * 100:.1f} %" if pd.notna(threshold) else "Non archivé"]):
        col.metric(label, value)
    st.info("Le score est une probabilité estimée non calibrée de la classe « Amplitude élevée ». "
            "La prévision porte sur l’amplitude intrajournalière de la séance cible, indépendamment du sens de variation du cours.")
    course, indicators = st.columns(2)
    with course:
        st.markdown("**Historique de la clôture ajustée jusqu’à J**")
        if quotes.empty:
            st.caption("Historique de cours indisponible.")
        else:
            line_chart(quotes.tail(60), "Clôture ajustée ($)")
    with indicators:
        labels = {"DailyRange": "Amplitude intrajournalière (%)", "RV20": "Volatilité annualisée sur 20 séances (%)",
                  "ATR14Normalized": "ATR 14 normalisé (%)", "VIX": "VIX (points)"}
        indicator = st.selectbox("Indicateur récent", list(labels), format_func=labels.get, key=f"{scope}_indicator")
        if history.empty:
            st.caption("Indicateurs indisponibles à cette date.")
        else:
            series = history.set_index("date")[indicator]
            line_chart(series if indicator == "VIX" else series.mul(100), labels[indicator])
    st.caption("Indicateurs récents disponibles à J ; amplitudes et volatilité ci-dessous exprimées en pourcentage.")
    recent = history.set_index("date")[["DailyRange", "RV20", "ATR14Normalized", "VIX"]].tail(5).copy()
    recent[["DailyRange", "RV20", "ATR14Normalized"]] *= 100
    st.dataframe(recent.rename(columns={"DailyRange": "Amplitude (%)", "RV20": "Volatilité annualisée 20 (%)",
                                       "ATR14Normalized": "ATR 14 (%)", "VIX": "VIX (points)"}), width="stretch")
    if pd.notna(row.get("observed_class")):
        amplitude = row.get("observed_amplitude", row.get("amplitude_next"))
        st.caption(f"Résultat observé de J+1 : {RISK_LABELS[int(row.observed_class)]} · amplitude {amplitude:.4f} %.")
    with st.expander("Traçabilité du signal"):
        st.write(f"Modèle : {row.get('model_name', 'Non archivé')} · version : {row.get('model_version', 'Non archivée')}")
        for field, label in [("generated_at_utc", "Généré en UTC"), ("archived_at_utc", "Archivé en UTC"),
                             ("model_sha256", "Empreinte du modèle"), ("signal_id", "Identifiant du signal")]:
            value = row.get(field)
            st.write(f"{label} : {value if pd.notna(value) else 'Non archivé'}")


def show_panel(out, data, snapshot, closes, scope, export_label="Exporter CSV", export_name="quantpilot_next_session.csv"):
    tickers = sorted(out.ticker.unique())
    filters, classes = st.columns(2)
    selected_tickers = filters.multiselect("Actions", tickers, placeholder="Toutes les actions", key=f"{scope}_tickers")
    selected_class = classes.multiselect("Classe", list(RISK_LABELS), format_func=RISK_LABELS.get,
                                        placeholder="Toutes les classes", key=f"{scope}_classes")
    shown = filter_signals(out, selected_tickers, selected_class)
    st.caption(f"{len(shown)} action(s) affichée(s) sur {len(out)} admissible(s). Score de classe élevée non calibré.")
    show_signals(shown, snapshot)
    st.download_button(export_label, shown.to_csv(index=False).encode("utf-8"), export_name, "text/csv")
    st.divider()
    show_action(data, shown, closes, scope)

try:
    data = load_data(DATASET_PATH, DATASET_PATH.stat().st_mtime_ns)
except FileNotFoundError:
    st.error("Dataset absent. Depuis le dossier QuantPilot_Risk_AI, exécutez « python -m risk_ai ».")
    st.stop()
except Exception as exc:
    st.error(str(exc))
    st.stop()

mode = st.sidebar.radio("Vue", ["Prochaine séance", "Signaux archivés", "Rejeu hors échantillon"])
if mode == "Prochaine séance":
    signal_date = data.date.max()
    latest = data.loc[data.date.eq(signal_date)]
    market_error = None
    try:
        snapshot, closes = load_market_snapshot(PRICES_PATH, PRICES_PATH.stat().st_mtime_ns, signal_date)
    except (OSError, ValueError, KeyError) as exc:
        snapshot = pd.DataFrame(columns=["ticker", "close", "change_pct", "trend"])
        closes = pd.DataFrame()
        market_error = str(exc)
    show_ticker_strip(snapshot)
    show_header()
    missing_files = [p.name for p in (MODELS_DIR / "latest.joblib", MODELS_DIR / "latest.json") if not p.is_file()]
    if missing_files:
        st.info(f"Prévision indisponible. Copiez {', '.join(missing_files)} depuis la sortie de train_risk.ipynb dans models/.")
        st.subheader(f"Indicateurs observés à la clôture du {signal_date:%d/%m/%Y}")
        st.dataframe(latest[["ticker", *FEATURES]].sort_values("ticker"))
        show_history(data, sorted(latest.ticker.unique()), closes)
        st.stop()
    try:
        bundle, metadata = load_bundle(MODELS_DIR / "latest.joblib", MODELS_DIR / "latest.json")
        st.caption(f"Modèle chargé : {metadata.get('model_name', bundle['model_name'])} · SHA-256 : {metadata['model_sha256']}")
    except Exception as exc:
        st.error(f"Modèle latest non disponible. Exécutez train_risk.ipynb dans Colab puis copiez models/latest.*. Détail: {exc}")
        st.stop()
    rows = latest.dropna(subset=FEATURES).copy()
    if rows.empty:
        st.warning("Aucune ligne avec les 22 features sur la dernière séance disponible.")
        st.stop()
    try:
        pred = issue_signals(rows, bundle, metadata, signal_date=signal_date, archive_path=runtime["archive"])
    except Exception as exc:
        st.error(str(exc))
        st.stop()
    else:
        out = rows[["date", "ticker", *FEATURES]].merge(pred, on=["date", "ticker"], validate="one_to_one")
        out["predicted_label"] = out.predicted_class.map(RISK_LABELS)
        accuracy = test_accuracy(bundle["model_name"])
        show_metrics(out, snapshot, signal_date, accuracy)
        st.subheader("Actions et signaux")
        if market_error:
            st.caption(f"Cours de clôture indisponibles. {market_error}")
        show_panel(out, data, snapshot, closes, "current")
        st.subheader("Informations et alertes")
        show_information(out, snapshot, signal_date, accuracy)
elif mode == "Signaux archivés":
    show_header()
    st.subheader("Signaux archivés")
    st.caption("Consultation en lecture seule : classes, scores et métadonnées sont ceux du signal original.")
    paths = {"Archives quotidiennes": runtime["archive"] or signal_store.DEFAULT_ARCHIVE_PATH,
             "Exemple archivé AAPL / MSFT": LEGACY_REPORTS_DIR / "step2_example" / "signals.sqlite3"}
    paths = {label: path for label, path in paths.items() if path.is_file()}
    if not paths:
        st.info("Aucune archive de signaux disponible.")
        st.stop()
    source = st.selectbox("Archive", list(paths))
    try:
        archived = read_archive(paths[source])
        if archived.empty:
            st.info("L’archive ne contient aucun signal.")
            st.stop()
        days = sorted(archived.signal_date.unique(), reverse=True)
        day = st.selectbox("Séance de signal archivée", days, format_func=lambda d: pd.Timestamp(d).strftime("%d/%m/%Y"))
        archived = archived[archived.signal_date.eq(day)]
        groups = list(archived[["model_name", "model_version", "model_sha256", "signal_kind"]].drop_duplicates().itertuples(index=False, name=None))
        group = st.selectbox("Version du signal", groups,
            format_func=lambda g: f"{g[0]} · {g[1]} · {SIGNAL_KINDS[g[3]]} · {g[2][:12]}")
        out = archived.loc[archived.model_sha256.eq(group[2]) & archived.signal_kind.eq(group[3])].copy()
        out["predicted_label"] = out.predicted_class.map(RISK_LABELS)
        snapshot, closes = load_market_snapshot(PRICES_PATH, PRICES_PATH.stat().st_mtime_ns, pd.Timestamp(day))
        show_panel(out, data, snapshot, closes, "archive", "Exporter le signal archivé CSV", "quantpilot_archived_signals.csv")
    except Exception as exc:
        st.error(f"Archive indisponible : {exc}")
else:
    show_header()
    st.subheader("Rejeu de prédictions hors échantillon archivées")
    st.caption("Un rejeu réévalue des prédictions déjà archivées sur une cible désormais observée; il ne s’agit pas d’un signal émis avant la séance.")
    sources = [p for p in [REPORTS_DIR / "validation_predictions.csv.gz", REPORTS_DIR / "test_predictions.csv.gz"] if p.exists()]
    if not sources:
        st.warning("Aucun rapport de prédictions Colab disponible dans reports/.")
        st.stop()
    pred_path = st.selectbox("Rapport", sources, format_func=lambda p: p.name)
    try:
        archived = pd.read_csv(pred_path, dtype={"ticker": "string"})
        missing = sorted({"date", "target_date", "ticker", "q", "y_pred"}.difference(archived.columns))
        if missing:
            raise ValueError(f"Colonnes absentes : {', '.join(missing)}.")
        archived["date"] = pd.to_datetime(archived["date"])
    except (OSError, EOFError, ValueError) as exc:
        st.error(f"Rapport illisible ({pred_path.name}) : {exc}")
        st.stop()
    if archived.dropna(subset=["date"]).empty:
        st.warning("Le rapport ne contient aucune séance datée.")
        st.stop()
    if "model" in archived:
        model_name = st.selectbox("Modèle", sorted(archived.model.dropna().unique()))
        archived = archived[archived.model.eq(model_name)]
    dates = sorted(archived.date.dropna().unique())
    if not dates:
        st.warning("Aucune séance disponible pour ce modèle.")
        st.stop()
    selected_date = st.selectbox("Séance de signal", dates, format_func=lambda d: pd.Timestamp(d).strftime("%d/%m/%Y"))
    replay_key = (str(pred_path), str(archived.get("model", pd.Series(dtype=str)).unique().tolist()), str(selected_date))
    if st.button("Rejouer cette séance"):
        try:
            replay = replay_archived_predictions(archived, data, selected_date)
            # Step 5 test predictions have their own evaluation artifact. Identify that
            # artifact, never substitute the final/latest model's fingerprint into OOS exports.
            evaluation_path = pred_path.parent / "models" / "evaluation.joblib"
            if pred_path.name == "test_predictions.csv.gz" and evaluation_path.is_file():
                _, report_meta = load_bundle(evaluation_path, evaluation_path.with_suffix(".json"))
                if not replay.q.eq(report_meta["amplitude_threshold_q"]).all():
                    raise ValueError("Le seuil du rapport ne correspond pas au modèle d’évaluation.")
                for field in ["model_name", "model_version", "model_sha256", "decision_threshold"]:
                    replay[field] = report_meta[field]
            st.session_state["replay_payload"] = (replay_key, legacy_replay_signals(replay))
        except Exception as exc:
            st.session_state.pop("replay_payload", None)
            st.error(str(exc))
    stored_replay = st.session_state.get("replay_payload")
    if stored_replay and stored_replay[0] == replay_key:
        out = stored_replay[1]
        snapshot, closes = load_market_snapshot(PRICES_PATH, PRICES_PATH.stat().st_mtime_ns, pd.Timestamp(selected_date))
        st.caption("Les métadonnées absentes de l’ancien rapport restent indiquées comme non archivées.")
        show_panel(out, data, snapshot, closes, "replay", "Exporter le rejeu CSV", "quantpilot_replay.csv")

