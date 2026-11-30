import pandas as pd
import streamlit as st

from risk_ai.config import DATASET_PATH, FEATURES, MODELS_DIR, REPORTS_DIR
from risk_ai.inference import load_bundle, predict_frame
from risk_ai.backtest import replay_archived_predictions

st.set_page_config(page_title="QuantPilot Risk AI V2.0", layout="wide")
st.title("QuantPilot Risk AI V2.0")
st.caption("Classification du risque d’amplitude intrajournalière à la prochaine séance boursière.")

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


def show_history(data, tickers):
    if tickers:
        choice = st.selectbox("Fiche action", tickers)
        st.subheader(f"Indicateurs historiques — {choice}")
        history = data[data.ticker.eq(choice)].sort_values("date").tail(60)
        st.line_chart(history.set_index("date")[["DailyRange", "RV20", "ATR14Normalized", "VIX"]].dropna())

try:
    data = load_data(DATASET_PATH, DATASET_PATH.stat().st_mtime_ns)
except FileNotFoundError:
    st.error("Dataset absent. Depuis le dossier QuantPilot_Risk_AI, exécutez « python -m risk_ai ».")
    st.stop()
except Exception as exc:
    st.error(str(exc))
    st.stop()

mode = st.sidebar.radio("Vue", ["Prochaine séance", "Rejeu hors échantillon"])
if mode == "Prochaine séance":
    signal_date = data.date.max()
    latest = data.loc[data.date.eq(signal_date)]
    missing_files = [p.name for p in (MODELS_DIR / "latest.joblib", MODELS_DIR / "latest.json") if not p.is_file()]
    if missing_files:
        st.info(f"Prévision indisponible. Copiez {', '.join(missing_files)} depuis la sortie de train_risk.ipynb dans models/.")
        st.subheader(f"Indicateurs observés à la clôture du {signal_date:%d/%m/%Y}")
        st.dataframe(latest[["ticker", *FEATURES]].sort_values("ticker"))
        show_history(data, sorted(latest.ticker.unique()))
        st.stop()
    try:
        bundle, metadata = load_bundle()
    except Exception as exc:
        st.error(f"Modèle latest non disponible. Exécutez train_risk.ipynb dans Colab puis copiez models/latest.*. Détail: {exc}")
        st.stop()
    rows = latest.dropna(subset=FEATURES).copy()
    if rows.empty:
        st.warning("Aucune ligne avec les 22 features sur la dernière séance disponible.")
        st.stop()
    try:
        pred = predict_frame(rows, bundle, metadata, signal_date=signal_date)
    except Exception as exc:
        st.error(str(exc))
        st.stop()
    else:
        out = rows[["date", "ticker", *FEATURES]].merge(pred, on=["date", "ticker"], validate="one_to_one")
        out["predicted_label"] = out.predicted_class.map({0: "Amplitude normale", 1: "Amplitude élevée"})
        st.info(f"Prévision calculée maintenant à partir de la clôture du {signal_date:%d/%m/%Y}, pour la séance suivante dans ce snapshot.")
        tickers = sorted(out.ticker.dropna().unique().tolist())
        selected_tickers = st.sidebar.multiselect("Actions", tickers, default=tickers)
        selected_class = st.sidebar.multiselect("Classe", [0, 1], default=[0, 1], format_func=lambda x: "Amplitude élevée" if x else "Amplitude normale")
        shown = out[out.ticker.isin(selected_tickers) & out.predicted_class.isin(selected_class)].sort_values("high_amplitude_score", ascending=False)
        st.subheader("Tableau de bord des actions")
        st.dataframe(shown[["ticker", "predicted_label", "high_amplitude_score", "amplitude_threshold_q", *FEATURES]])
        st.download_button("Exporter CSV", shown.to_csv(index=False).encode("utf-8"), "quantpilot_next_session.csv", "text/csv")
        show_history(data, shown.ticker.tolist())
else:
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
    if st.button("Rejouer cette séance"):
        try:
            replay = replay_archived_predictions(archived, data, selected_date)
            replay["observed_label"] = replay.observed_class.map({0: "Amplitude normale", 1: "Amplitude élevée"})
            st.dataframe(replay)
            st.download_button("Exporter le rejeu CSV", replay.to_csv(index=False).encode("utf-8"), "quantpilot_replay.csv", "text/csv")
        except Exception as exc:
            st.error(str(exc))

