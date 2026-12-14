from datetime import datetime, timezone
from html import escape
import json
import sqlite3

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from risk_ai.config import BOURSE_ROOT, DATASET_PATH, FEATURES, MODELS_DIR, PRICES_PATH, REPORTS_DIR
from risk_ai.config import REPORTS_DIR as LEGACY_REPORTS_DIR
from risk_ai.config import PRICES_PATH as SOURCE_PRICES_PATH, MARKET_PATH as SOURCE_MARKET_PATH
from risk_ai.inference import load_bundle
from risk_ai import signals as signal_store
from risk_ai.backtest import replay_archived_predictions
from risk_ai.presentation import (RISK_LABELS, SIGNAL_KINDS, action_history, filter_signals,
                                  legacy_replay_signals, read_archive, signal_table)
from risk_ai.comparison import (filter_comparisons, comparison_summary, comparison_confusion,
                                merge_comparison_archives, source_date_coverage)
from risk_ai.batch_replay import DEFAULT_ARCHIVE as BATCH_ARCHIVE, signal_session, target_sessions, year_archive, default_models_dir
from risk_ai.runtime import load_runtime
from risk_ai.home import home_context, market_snapshot
from risk_ai.interface import chart_colors, navigation, style_chart
from risk_ai.cycle_schedule import countdown_label, cycle_feedback, read_task_schedule, upcoming_run

runtime = load_runtime()
DATASET_PATH, PRICES_PATH = runtime["dataset"], runtime["prices"]
MODELS_DIR, REPORTS_DIR = runtime["models"], runtime["reports"]

st.set_page_config(page_title="QuantAmplitude", layout="wide", initial_sidebar_state="collapsed")

ACCENT = "#426328"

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
    """Read the exact preceding NYSE close; never shift across a missing session."""
    prices = pd.read_parquet(path, columns=["date", "ticker", "close"])
    prices["date"] = pd.to_datetime(prices["date"])
    return market_snapshot(prices, pd.Timestamp(signal_date))


def show_ticker_strip(snapshot):
    if snapshot.empty:
        return
    items = []
    for quote in snapshot.itertuples(index=False):
        change = quote.change_pct
        direction = "flat"
        change_text = "Indisponible"
        if pd.notna(change):
            direction = "up" if change > 0 else "down" if change < 0 else "flat"
            precision = 3 if 0 < abs(change) < .005 else 2
            change_text = f"{change:+.{precision}f} %".replace(".", ",") if change else "0,00 %"
        detail = '<span class="flat">Indisponible</span>'
        if pd.notna(quote.close):
            close_text = f"{quote.close:,.2f}".replace(",", " ").replace(".", ",")
            detail = f'{close_text} $ <span class="{direction}">({change_text})</span>'
        items.append(
            f'<span class="qp-quote"><strong>{escape(str(quote.ticker))}</strong> '
            f'{detail}</span>'
        )
    quotes = "".join(items)
    if snapshot.attrs.get("date") is not None:
        st.caption(f"Clôtures ajustées du {snapshot.attrs['date']:%d/%m/%Y} · "
                   f"variation depuis le {snapshot.attrs['previous_date']:%d/%m/%Y}")
    st.html(f"""
    <div class="qp-ticker" style="--qp-duration:{len(items) * 2}s" tabindex="0" role="region"
         aria-label="Cours de clôture et variation en séance">
        <div class="qp-track">
            <div class="qp-group">{quotes}</div>
            <div class="qp-group qp-repeat" aria-hidden="true">{quotes}</div>
        </div>
    </div>
    """)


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


def show_metrics(out, snapshot, signal_date, quote_date=None):
    changes = snapshot["change_pct"].dropna()
    rising = int(changes.gt(0).sum())
    high_risk = int(out.predicted_class.eq(1).sum())
    metrics = [
        ("Actions en hausse", f"{rising} / {len(changes)}" if len(changes) else "—",
         "Actions dont le cours ajusté progresse par rapport à la clôture précédente."),
        ("Amplitude élevée", f"{high_risk} / {len(out)}" if not out.empty else "—",
         "Nombre d’actions classées en amplitude élevée dans la prévision archivée affichée."),
        ("Date des cours", f"{quote_date:%d/%m/%Y}" if quote_date is not None else "Indisponible",
         "Dernière séance clôturée avec des cours disponibles localement."),
        ("Données utilisées (J)", f"{signal_date:%d/%m/%Y}" if signal_date is not None else "—",
         "Date des données utilisées pour les prévisions affichées."),
        ("Séance cible (J+1)", f"{pd.Timestamp(out.target_date.iloc[0]):%d/%m/%Y}" if not out.empty else "—",
         "Séance visée par la prévision archivée, indépendante de la date des cours affichés."),
    ]
    with st.container(key="quote_metrics"):
        for column, (label, value, help_text) in zip(st.columns(len(metrics)), metrics):
            column.metric(label, value, help=help_text)


def show_signals(shown, snapshot, recent_snapshot=None):
    table = signal_table(shown, snapshot)
    same_close = False
    if recent_snapshot is not None:
        recent = recent_snapshot[["ticker", "close", "change_pct"]].rename(columns={"close": "recent_close"})
        table = table.merge(recent, on="ticker", how="left", validate="one_to_one")
        same_close = not shown.empty and shown.signal_date.eq(recent_snapshot.attrs.get("date")).all()
        if same_close:
            table = table.drop(columns="recent_close")
    st.dataframe(
        table,
        width="stretch",
        hide_index=True,
        height=440,
        column_config={
            "ticker": st.column_config.TextColumn("Ticker", width=74, pinned=True),
            "predicted_label": st.column_config.TextColumn("Signal de risque", width=145),
            "close": st.column_config.NumberColumn("Clôture ajustée récente" if same_close else "Clôture ajustée utilisée", width=155, format="$%.2f"),
            "high_amplitude_score_pct": st.column_config.ProgressColumn(
                "Score « Amplitude élevée »", width=175, format="%.1f %%", min_value=0, max_value=100, color=ACCENT,
                help="Score non calibré de la classe élevée, quelle que soit la classe prédite."),
            "signal_date": st.column_config.DateColumn("Données utilisées (J)", format="DD/MM/YYYY"),
            "target_date": st.column_config.DateColumn("Séance cible (J+1)", format="DD/MM/YYYY"),
            "signal_status": st.column_config.TextColumn("Statut du signal"),
            "trend": st.column_config.LineChartColumn("7 séances", width=110, color=ACCENT),
            "recent_close": st.column_config.NumberColumn("Clôture ajustée récente", format="$%.2f"),
            "change_pct": st.column_config.NumberColumn("Variation de clôture (%)", format="%+.2f %%"),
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
    figure = go.Figure(go.Scatter(x=series.index, y=series, mode="lines",
                                  line=dict(color=chart_colors()["line"], width=2)))
    st.plotly_chart(style_chart(figure, label), width="stretch", theme=None)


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
    score_label = "Score « Amplitude élevée »"
    for col, label, value in zip(st.columns(4),
            ["Données utilisées (J)", "Séance cible (J+1)", "Classe prédite", score_label],
            [f"{day:%d/%m/%Y}", f"{target:%d/%m/%Y}", RISK_LABELS[int(row.predicted_class)],
             f"{row.high_amplitude_score * 100:.1f} %"]):
        col.metric(label, value, help=(
            "Probabilité estimée non calibrée de la classe élevée, quel que soit le sens de variation du cours."
            if label == score_label else None))
    quotes = closes[choice].loc[closes.index <= day].dropna() if choice in closes else pd.Series(dtype=float)
    closing = quotes.loc[day] if day in quotes.index else None
    threshold = row.get("decision_threshold")
    for col, label, value in zip(st.columns(3),
            ["Clôture ajustée utilisée", "Seuil d’amplitude q", "Seuil de décision du score"],
            [f"${closing:,.2f}" if closing is not None else "Indisponible",
             f"{row.amplitude_threshold_q:.4f} %",
             f"{threshold * 100:.1f} %" if pd.notna(threshold) else "Non archivé"]):
        col.metric(label, value)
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
    recent = history.set_index("date")[["DailyRange", "RV20", "ATR14Normalized", "VIX"]].tail(5).copy()
    recent[["DailyRange", "RV20", "ATR14Normalized"]] *= 100
    st.dataframe(recent.rename(columns={"DailyRange": "Amplitude (%)", "RV20": "Volatilité annualisée 20 (%)",
                                       "ATR14Normalized": "ATR 14 (%)", "VIX": "VIX (points)"}), width="stretch")
    if pd.notna(row.get("observed_class")):
        amplitude = row.get("observed_amplitude", row.get("amplitude_next"))
        st.caption(f"Résultat observé de J+1 : {RISK_LABELS[int(row.observed_class)]} · amplitude {amplitude:.4f} %.")
    elif row.get("result_status") == "pending":
        st.caption("Résultat de J+1 en attente.")
    with st.expander("Traçabilité du signal"):
        st.write(f"Modèle : {row.get('model_name', 'Non archivé')} · version : {row.get('model_version', 'Non archivée')}")
        for field, label in [("generated_at_utc", "Généré en UTC"), ("archived_at_utc", "Archivé en UTC"),
                             ("model_sha256", "Empreinte du modèle"), ("signal_id", "Identifiant du signal")]:
            value = row.get(field)
            st.write(f"{label} : {value if pd.notna(value) else 'Non archivé'}")


def show_panel(out, data, snapshot, closes, scope, export_label="Exporter CSV", export_name="quantpilot_next_session.csv", recent_snapshot=None):
    tickers = sorted(out.ticker.unique())
    filters, classes, download = st.columns([1, 1, 0.65], vertical_alignment="bottom")
    selected_tickers = filters.multiselect("Actions", tickers, placeholder="Toutes les actions", key=f"{scope}_tickers")
    selected_class = classes.multiselect("Classe", list(RISK_LABELS), format_func=RISK_LABELS.get,
                                        placeholder="Toutes les classes", key=f"{scope}_classes")
    shown = filter_signals(out, selected_tickers, selected_class)
    with download:
        st.download_button(export_label, shown.to_csv(index=False).encode("utf-8"), export_name, "text/csv",
                           type="primary", on_click="ignore")
    if len(shown) != len(out):
        st.caption(f"{len(shown)} actions sur {len(out)} correspondent aux filtres.")
    show_signals(shown, snapshot, recent_snapshot)
    st.divider()
    show_action(data, shown, closes, scope)


def show_home():
    st.title("Prévisions")
    selection = st.radio("Mode de prévision", ["Données récentes", "Rejeu historique"],
                         horizontal=True, key="home_mode")
    historical = selection == "Rejeu historique"
    try:
        context = home_context(runtime, historical=historical)
    except (OSError, ValueError, sqlite3.Error) as exc:
        st.caption("Cours de clôture en attente")
        with st.expander("Détail de l’indisponibilité"):
            st.write(str(exc))
        return
    out, snapshot, data = context["signals"].copy(), context["snapshot"], context["data"]
    day = out.signal_date.iloc[0] if not out.empty else None
    current = not out.empty and out.target_date.eq(context["expected_target"]).any()
    if historical:
        status = "Rejeu historique" if not out.empty else "Aucun rejeu historique archivé"
    elif context["quote_date"] is None or context["quote_date"] < context["latest_closed"]:
        status = f"Cours de clôture en attente · {context['latest_closed']:%d/%m/%Y}"
    elif not current:
        status = f"Prévision pas encore publiée · cible du {context['expected_target']:%d/%m/%Y}"
    elif snapshot.close.isna().any():
        status = f"Prévisions disponibles · cours de clôture en attente pour {int(snapshot.close.isna().sum())} action(s)"
    else:
        status = "Prévisions disponibles"
    if out.empty:
        out = pd.DataFrame(columns=["predicted_class", "target_date"])
    show_metrics(out, snapshot, day, context["quote_date"])
    with st.container(key="home_status"):
        st.caption(status)
    show_ticker_strip(snapshot)
    if out.empty:
        st.subheader("Cours disponibles")
        price_table = snapshot[["ticker", "close", "change_pct"]].copy()
        price_table.attrs = {}
        st.dataframe(price_table, hide_index=True, width="stretch",
            column_config={"ticker": "Action", "close": st.column_config.NumberColumn("Clôture ajustée", format="$%.2f"),
                           "change_pct": st.column_config.NumberColumn("Variation (%)", format="%+.2f %%")})
        return
    features = data.loc[data.date.eq(day), ["date", "ticker", *FEATURES]]
    if not features.empty:
        out = out.merge(features, on=["date", "ticker"], how="left", validate="one_to_one")
    else:
        for feature in FEATURES:
            out[feature] = float("nan")
    out["predicted_label"] = out.predicted_class.map(RISK_LABELS)
    title = "Prévisions archivées" if historical else "Prévisions par action"
    st.subheader(title if historical or current else "Dernière prévision archivée")
    show_panel(out, data, context["signal_snapshot"], context["signal_closes"], "current",
               recent_snapshot=None if historical else snapshot)
    with st.expander("Performance historique"):
        path = context["reports"] / "test_metrics.csv"
        try:
            accuracy = read_test_accuracy(path, path.stat().st_mtime_ns, out.model_name.iloc[0])
        except (OSError, ValueError):
            accuracy = None
        st.metric("Exactitude au test", f"{accuracy:.1%}" if accuracy is not None else "—")
        st.caption("Évaluation historique exploratoire ; cette mesure ne décrit pas la séance affichée.")
    with st.expander("Traçabilité"):
        first = out.iloc[0]
        st.write(f"Modèle du signal archivé : {first.model_name} · version {first.model_version}")
        st.write(f"SHA-256 : {first.model_sha256}")
        st.write(f"Généré en UTC : {first.generated_at_utc}")

def show_comparison_charts(shown):
    if shown.ticker.nunique() != 1 or shown.target_date.nunique() < 2:
        return
    st.subheader(f"Fiche action · {shown.ticker.iloc[0]}")
    colors = chart_colors()
    for (kind, version), rows in shown.groupby(["signal_kind", "model_sha256"], sort=True):
        rows = rows.sort_values("target_date")
        st.caption(f"{SIGNAL_KINDS[kind]} · {rows.model_version.iloc[0]}")
        amplitudes, scores = st.columns([1.3, 1])
        amplitude = go.Figure()
        for field, name, color, dash in [
            ("observed_amplitude", "Amplitude réelle", colors["line"], "solid"),
            ("amplitude_threshold_q", "Seuil q archivé", colors["threshold"], "dash"),
        ]:
            amplitude.add_scatter(x=rows.target_date, y=rows[field], name=name, mode="lines+markers",
                                  connectgaps=False, line=dict(color=color, dash=dash),
                                  hovertemplate="%{y:.2f} %")
        score = go.Figure(go.Scatter(x=rows.target_date, y=rows.high_amplitude_score_pct,
                                    mode="lines+markers", line=dict(color=colors["line"]),
                                    hovertemplate="%{y:.1f} %<extra></extra>"))
        style_chart(score, "Score de classe élevée (%)").update_yaxes(range=[0, 100], ticksuffix=" %")
        amplitudes.plotly_chart(style_chart(amplitude, "Amplitude (%)"), width="stretch", theme=None,
                                key=f"comparison_amplitude_{kind}_{version}")
        scores.plotly_chart(score, width="stretch", theme=None, key=f"comparison_score_{kind}_{version}")


def comparison_daily_archive():
    if runtime["daily_followup"] and runtime["archive"] is not None:
        return runtime["archive"]
    return BOURSE_ROOT / "reports/qpai-local-followup/cycle/daily_signals.sqlite3"


def show_comparisons(daily_archive):
    st.title("Prévisions vs résultats observés")
    history_root = year_archive(2026).parent.parent
    historical = {f"Historique {path.parent.name}": path
                  for path in sorted(history_root.glob("[0-9][0-9][0-9][0-9]/signals.sqlite3"))
                  if int(path.parent.name) >= 2026}
    candidates = {
        **historical,
        "Suivi quotidien": daily_archive,
        "Démo historique — nouveau modèle": LEGACY_REPORTS_DIR / "step6_final/demo/signals.sqlite3",
        "Suivi prospectif — nouveau modèle": LEGACY_REPORTS_DIR / "step6_final/prospective/signals.sqlite3",
        "Rejeux historiques par lot": BATCH_ARCHIVE,
        "Archive du profil": runtime["archive"] or signal_store.DEFAULT_ARCHIVE_PATH,
        "Exemple historique AAPL / MSFT": LEGACY_REPORTS_DIR / "step2_example/signals.sqlite3",
    }
    paths, seen = {}, set()
    for label, path in candidates.items():
        resolved = path.resolve()
        if (path.is_file() or label == "Suivi quotidien") and resolved not in seen:
            paths[label] = path
            seen.add(resolved)
    if not any(path.is_file() for path in paths.values()):
        st.info("Aucune archive disponible. Aucun signal ne sera créé depuis cette vue.")
        return
    if "Historique 2026" in paths:
        def use_year_history():
            st.session_state["comparison_sources"] = ["Historique 2026"]
            st.session_state["comparison_date_mode"] = "Une séance"
            st.session_state["comparison_search"] = False
            for key in ["comparison_date", "comparison_dates", "comparison_range", "comparison_search_date",
                        "comparison_month", "comparison_target_year", "comparison_tickers",
                        "comparison_kinds", "comparison_models"]:
                st.session_state.pop(key, None)

        st.button("Charger l’historique 2026", on_click=use_year_history, key="comparison_year", type="primary")
    defaults = [*historical, "Suivi quotidien"]
    if not historical and not daily_archive.is_file():
        legacy = [name for name in paths if name.startswith(("Démo historique", "Suivi prospectif"))]
        defaults.extend(legacy or [next(name for name, path in paths.items() if path.is_file())])
    sources = st.multiselect("Archives", list(paths), default=defaults or list(paths)[:1],
                             placeholder="Sélectionner les archives", key="comparison_sources")
    if not sources:
        st.info("Sélectionnez au moins une archive à consulter.")
        return
    frames, unavailable_reasons = [], {}
    for name in sources:
        if name == "Suivi quotidien" and not paths[name].is_file():
            continue
        try:
            archived = read_archive(paths[name])
        except (OSError, ValueError, sqlite3.Error) as exc:
            st.error(f"Archive indisponible ({name}) : {exc}")
            continue
        if not archived.empty:
            frames.append(archived.assign(archive_source=name))
        report_path = paths[name].with_suffix(".report.json")
        if report_path.is_file():
            try:
                assessment = json.loads(report_path.read_text(encoding="utf-8"))
                unavailable_reasons.update({pd.Timestamp(row["target_date"]): row["reason"]
                    for row in assessment.get("sessions", []) if row.get("status") == "unavailable" and row.get("reason")})
            except (OSError, ValueError, KeyError):
                st.caption(f"Rapport de couverture indisponible pour {name} ; l’archive reste consultable.")
    if not frames:
        st.info("Aucun signal archivé dans les archives sélectionnées.")
        return
    rows = merge_comparison_archives(frames)
    first = pd.Timestamp("2026-01-01")
    rows = rows.loc[rows.target_date.ge(first)]
    if rows.empty:
        st.info("Aucun signal archivé à partir du 01/01/2026 dans les archives sélectionnées.")
        return
    st.caption(f"{rows.target_date.nunique()} séances cibles archivées à partir du 01/01/2026")
    coverage = source_date_coverage([SOURCE_PRICES_PATH, SOURCE_MARKET_PATH, PRICES_PATH,
        *sorted((LEGACY_REPORTS_DIR / "step6_final/prospective").glob("snapshot_*/prices.parquet"))])
    has_daily_signals = rows.archive_source.eq("Suivi quotidien").any()
    mixed = has_daily_signals and rows.archive_source.nunique() > 1
    date_mode = st.radio("Choix des séances cibles",
                         ["Une séance", "Plusieurs séances", "Plage de dates", "Par mois", "Par année"],
                         index=int(mixed), horizontal=True, key="comparison_date_mode")
    calendar_rows = []
    try:
        archived_dates = rows.groupby("target_date").signal_date.first().to_dict()
        options = sorted(archived_dates, reverse=True)
        if date_mode == "Une séance":
            observed_dates = rows.loc[rows.comparison_status.ne("En attente"), "target_date"]
            default = observed_dates.max() if len(observed_dates) and not has_daily_signals else rows.target_date.max()
            previous_date = st.session_state.get("comparison_date")
            if previous_date in archived_dates:
                default = previous_date
            selected = st.selectbox("Séance cible (J+1)", options, index=options.index(default),
                format_func=lambda value: pd.Timestamp(value).strftime("%d/%m/%Y"), key="comparison_date")
            if st.checkbox("Rechercher une date non archivée", key="comparison_search"):
                selected = pd.Timestamp(st.date_input("Date cible recherchée", value=pd.Timestamp(selected).date(),
                    min_value=first.date(), key="comparison_search_date"))
            target_dates = selected_dates = [pd.Timestamp(selected)]
        elif date_mode == "Plusieurs séances":
            target_dates = st.multiselect("Séances cibles (J+1)", options,
                format_func=lambda value: pd.Timestamp(value).strftime("%d/%m/%Y"),
                placeholder="Toutes les séances archivées", key="comparison_dates")
            selected_dates = target_dates or sorted(rows.target_date.unique())
        elif date_mode == "Par mois":
            months = sorted({target.to_period("M") for target in options}, reverse=True)
            month = st.selectbox("Mois cible", months, format_func=lambda value: value.strftime("%m/%Y"),
                                 key="comparison_month")
            target_dates = selected_dates = [target for target in options if target.to_period("M") == month]
        elif date_mode == "Par année":
            year = st.selectbox("Année cible", sorted({target.year for target in options}, reverse=True),
                                key="comparison_target_year")
            target_dates = selected_dates = [target for target in options if target.year == year]
        else:
            interval = st.date_input("Plage de séances cibles (bornes incluses)",
                value=(rows.target_date.min().date(), rows.target_date.max().date()),
                min_value=first.date(), key="comparison_range")
            if len(interval) != 2:
                st.info("Choisissez les deux bornes de la plage.")
                return
            target_dates = selected_dates = target_sessions(*interval)
            if not selected_dates:
                st.info("Cette plage ne contient aucune séance NYSE.")
        for target in selected_dates:
            if target in archived_dates:
                calendar_rows.append({"Séance cible (J+1)": target, "Données utilisées (J)": archived_dates[target],
                                      "Archive": "Signal présent"})
                continue
            try:
                day, _ = signal_session(target)
            except ValueError:
                calendar_rows.append({"Séance cible (J+1)": target, "Données utilisées (J)": pd.NaT,
                                      "Archive": "Marché fermé — Aucun signal archivé"})
                st.info(f"{target:%d/%m/%Y} — Marché fermé au NYSE ; aucune séance cible ni signal archivé.")
                continue
            calendar_rows.append({"Séance cible (J+1)": target, "Données utilisées (J)": day,
                                  "Archive": "Aucun signal archivé"})
            explanation = (f"Rejeu indisponible : {unavailable_reasons[target]}" if target in unavailable_reasons else
                           "Préparer le rejeu par la commande dédiée, puis sélectionner son archive.")
            st.info(f"{target:%d/%m/%Y} — Aucun signal archivé (données à J : {day:%d/%m/%Y}). " + explanation)
    except (ValueError, ImportError) as exc:
        st.error(f"Calendrier NYSE indisponible : {exc}")
        return
    actions, kinds = st.columns(2)
    tickers = actions.multiselect("Actions", sorted(rows.ticker.unique()), placeholder="Toutes les actions",
                                  key="comparison_tickers")
    selected_kinds = kinds.multiselect("Types de signal", list(SIGNAL_KINDS),
        format_func=SIGNAL_KINDS.get, placeholder="Tous les types", key="comparison_kinds")
    identities = rows[["model_name", "model_version", "model_sha256"]].drop_duplicates()
    model_labels = {row.model_sha256: f"{row.model_name} · {row.model_version}"
                    for row in identities.itertuples(index=False)}
    duplicates = {label for label in model_labels.values() if list(model_labels.values()).count(label) > 1}
    if duplicates:
        for index, (sha, label) in enumerate(model_labels.items(), start=1):
            if label in duplicates:
                model_labels[sha] = f"{label} (artefact {index})"
    models = st.multiselect("Modèles archivés", list(model_labels), format_func=model_labels.get,
                            placeholder="Tous les modèles", key="comparison_models")
    shown = filter_comparisons(rows, target_dates, tickers, selected_kinds, models)
    if date_mode == "Plage de dates" and not target_dates:
        shown = shown.iloc[:0]
    summary = comparison_summary(shown)
    for col, label, field in zip(st.columns(5),
            ["Séances cibles couvertes", "Évaluées", "Correctes", "Incorrectes", "En attente"],
            ["sessions", "evaluated", "correct", "incorrect", "pending"]):
        col.metric(label, summary[field])
    if shown.empty:
        st.info("Aucun signal ne correspond aux filtres.")
    table = shown[["ticker", "signal_date", "target_date", "signal_status", "predicted_label",
        "high_amplitude_score_pct", "amplitude_threshold_q", "observed_amplitude", "observed_label",
        "comparison_status", "archive_source"]]
    st.download_button("Exporter le tableau CSV", table.to_csv(index=False).encode("utf-8"),
                       "quantamplitude_comparaison.csv", "text/csv", type="primary", on_click="ignore")
    st.dataframe(table, hide_index=True, width="stretch", column_order=[
        "ticker", "signal_date", "target_date", "predicted_label", "observed_label", "observed_amplitude",
        "comparison_status", "archive_source", "high_amplitude_score_pct", "amplitude_threshold_q", "signal_status"],
        column_config={
            "ticker": st.column_config.TextColumn("Action", pinned=True),
            "signal_date": st.column_config.DateColumn("Date J", format="DD/MM/YYYY"),
            "target_date": st.column_config.DateColumn("Cible J+1", format="DD/MM/YYYY"),
            "signal_status": st.column_config.TextColumn("Type de signal"),
            "archive_source": st.column_config.TextColumn("Archive source"),
            "predicted_label": st.column_config.TextColumn("Classe prédite"),
            "high_amplitude_score_pct": st.column_config.NumberColumn("Score élevé", format="%.1f %%",
                                                                      help="Score non calibré de la classe élevée."),
            "amplitude_threshold_q": st.column_config.NumberColumn("Seuil d’amplitude q", format="%.4f %%"),
            "observed_amplitude": st.column_config.NumberColumn("Amplitude réelle", format="%.2f %%"),
            "observed_label": st.column_config.TextColumn("Classe observée"),
            "comparison_status": st.column_config.TextColumn("Comparaison"),
        })
    show_comparison_charts(shown)
    if not shown.empty:
        st.subheader("Performance par type de signal")
    for (kind, sha), group in shown.groupby(["signal_kind", "model_sha256"], sort=True):
        st.markdown(f"**{SIGNAL_KINDS.get(kind, kind)} · {model_labels[sha]}**")
        stats = comparison_summary(group)
        st.metric(f"Taux de prévisions correctes — {SIGNAL_KINDS.get(kind, kind)}",
                  f"{stats['accuracy']:.1%}" if stats["accuracy"] is not None else "—")
        st.caption(f"{stats['correct']} correctes sur {stats['evaluated']} évaluées ; "
                   f"{stats['incorrect']} incorrectes ; {stats['pending']} en attente ; {stats['sessions']} séance(s) cible(s).")
        matrix = comparison_confusion(group)
        st.dataframe(matrix, width="stretch")
        st.caption(f"Lignes : réalité ; colonnes : prévision. Fausses alertes : {matrix.iloc[0, 1]}. "
                   f"Amplitudes élevées manquées : {matrix.iloc[1, 0]}.")
        if not stats["evaluated"]:
            st.info("Aucun résultat observé disponible dans cette sélection ; taux non calculable.")
    with st.expander("Traçabilité des signaux comparés"):
        st.dataframe(shown[["ticker", "target_date", "signal_id", "model_name", "model_version", "model_sha256",
                            "generated_at_utc", "archived_at_utc", "archive_source"]], hide_index=True, width="stretch")
    with st.expander("Calendrier et couverture des données"):
        st.dataframe(pd.DataFrame(calendar_rows), hide_index=True, width="stretch")
        st.dataframe(coverage, hide_index=True, width="stretch")
        if unavailable_reasons:
            st.dataframe(pd.DataFrame([{"Cible indisponible": date, "Motif": reason}
                                       for date, reason in sorted(unavailable_reasons.items())]),
                         hide_index=True, width="stretch")
        st.caption("La disponibilité d’un cours ne garantit pas un historique complet pour les 22 indicateurs, "
                   "ni un modèle admissible. Le rapport de la commande de rejeu détaille les refus.")


@st.fragment(run_every=60)
def watch_daily_archive(path):
    signature = []
    for file in (path, path.with_name(path.name + "-wal"), path.with_name("daily_status.json")):
        try:
            stamp = file.stat()
            signature.append((stamp.st_mtime_ns, stamp.st_size))
        except FileNotFoundError:
            signature.append(None)
    previous = st.session_state.get("daily_archive_signature")
    st.session_state["daily_archive_signature"] = signature
    if previous is not None and previous != signature:
        st.rerun()


@st.cache_data(ttl=15, show_spinner=False)
def scheduled_cycle():
    return read_task_schedule()


@st.fragment(run_every=1)
def show_cycle_countdown():
    now = datetime.now(timezone.utc)
    previous = st.session_state.get("cycle_countdown_next")
    if previous is not None and previous <= now:
        scheduled_cycle.clear()
    schedule = scheduled_cycle()
    now = datetime.now(timezone.utc)
    if previous is not None and previous <= now:
        st.session_state["cycle_countdown_due"] = previous
    next_run = upcoming_run(schedule, now)
    st.session_state["cycle_countdown_next"] = next_run or (previous if previous and previous > now else None)
    title, detail = countdown_label(schedule, now)
    since = st.session_state.get("cycle_countdown_due")
    if schedule is not None and schedule.last_run is not None:
        since = max(since, schedule.last_run) if since else schedule.last_run
    message = cycle_feedback(BOURSE_ROOT / "reports/qpai-local-followup", schedule, since=since)
    with st.container(border=True):
        st.markdown(f"**{title}**")
        if detail:
            st.caption(detail)
        if message:
            st.caption(message)


mode = navigation()
show_cycle_countdown()
if mode == "Prévisions vs résultats observés":
    daily_archive = comparison_daily_archive()
    watch_daily_archive(daily_archive)
    show_comparisons(daily_archive)
    st.stop()

if mode == "Prochaine séance":
    if runtime["daily_followup"] and runtime["archive"] is not None:
        watch_daily_archive(runtime["archive"])
    show_home()
    st.stop()

historical_data_path, historical_prices_path = DATASET_PATH, PRICES_PATH
if mode == "Rejeu hors échantillon" and REPORTS_DIR.resolve() == default_models_dir().parent.resolve():
    frozen = LEGACY_REPORTS_DIR.parent / "experiments/step5_preparation"
    if (frozen / "risk_dataset.parquet").is_file() and (frozen / "prices.parquet").is_file():
        historical_data_path, historical_prices_path = frozen / "risk_dataset.parquet", frozen / "prices.parquet"
try:
    data = load_data(historical_data_path, historical_data_path.stat().st_mtime_ns)
except FileNotFoundError:
    st.error("Dataset absent. Depuis le dossier QuantPilot_Risk_AI, exécutez « python -m risk_ai ».")
    st.stop()
except Exception as exc:
    st.error(str(exc))
    st.stop()

if mode == "Signaux archivés":
    st.title("Signaux archivés")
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
    st.title("Rejeu hors échantillon")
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
        snapshot, closes = load_market_snapshot(historical_prices_path, historical_prices_path.stat().st_mtime_ns, pd.Timestamp(selected_date))
        st.caption("Les métadonnées absentes de l’ancien rapport restent indiquées comme non archivées.")
        show_panel(out, data, snapshot, closes, "replay", "Exporter le rejeu CSV", "quantpilot_replay.csv")

