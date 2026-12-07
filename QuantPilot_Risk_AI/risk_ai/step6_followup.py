"""Real-clock prospective monitoring in separate files; never modifies original prices or models."""
import argparse
import json
from pathlib import Path

import pandas as pd

from .__main__ import prepare_dataset
from .config import BOURSE_ROOT, FEATURES, PROJECT_DIR
from .inference import load_bundle
from .session_calendar import _nyse_schedule, session_pair
from .signals import associate_results, issue_signals, read_signals
from .step5_preparation import DEFAULT_PREPARATION

OUTPUT = PROJECT_DIR / "reports" / "step6_final"


def selected_model():
    manifest = json.loads((DEFAULT_PREPARATION / "manifest.json").read_text(encoding="utf-8"))
    return DEFAULT_PREPARATION / manifest["run_directory"] / "models"


def current_session():
    now = pd.Timestamp.now(tz="UTC")
    schedule = _nyse_schedule(now.year)
    complete = schedule[pd.to_datetime(schedule.close, utc=True).le(now)]
    day = pd.Timestamp(complete.date.max())
    return now, day, session_pair(day)


def run(refresh_outcomes=False):
    folder = OUTPUT / "prospective"
    folder.mkdir(parents=True, exist_ok=True)
    now, day, pair = current_session()
    state = {"checked_at_utc": now.isoformat(), "latest_completed_session": str(day.date()),
             "target_session": str(pair["target_date"].date()), "target_open_at_utc": pair["target_open_at_utc"].isoformat(),
             "target_close_at_utc": pair["target_close_at_utc"].isoformat(),
             "prospective_sessions_observed": 0}
    archive = folder / "signals.sqlite3"
    try:
        if not refresh_outcomes and now >= pair["target_open_at_utc"]:
            raise ValueError("La fenêtre prospective est fermée pour la dernière séance complète.")
        if refresh_outcomes and not archive.is_file():
            raise ValueError("Aucun signal prospectif archivé à évaluer.")
        if refresh_outcomes and archive.is_file():
            existing = read_signals(archive, with_results=True)
            pending = existing[existing.result_status.eq("pending")]
            reference = pending.iloc[0] if not pending.empty else existing.iloc[-1]
            state.update(target_session=str(reference.target_date.date()),
                         target_open_at_utc=reference.target_open_at_utc.isoformat(),
                         target_close_at_utc=reference.target_close_at_utc.isoformat())
            if not pending.empty and now < pending.target_close_at_utc.min():
                state.update(status="pending", reason="La séance cible n'est pas encore clôturée.",
                    target_session=str(pending.target_date.min().date()), signals=len(existing),
                    model_sha256=existing.model_sha256.iloc[0],
                    prospective_sessions_observed=int(existing.loc[existing.signal_kind.eq("prospective") &
                        existing.result_status.eq("observed"), "target_date"].nunique()),
                    generated_at_utc=existing.generated_at_utc.min().isoformat())
                (folder / "status.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
                print(json.dumps(state, indent=2))
                return state
        # Fetch a complete independently adjusted recent history, without merging/replacing original sources.
        import yfinance as yf
        from src.ingestion import fetch_market, fetch_prices, load_tickers
        cache = PROJECT_DIR / ".pytest_cache" / "yfinance_step6"
        cache.mkdir(parents=True, exist_ok=True)
        yf.set_tz_cache_location(str(cache))
        start = (day - pd.Timedelta(days=210)).strftime("%Y-%m-%d")
        end = (day + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        tickers = load_tickers(BOURSE_ROOT / "tickers.txt")
        # Fail fast on connection/provider failure before downloading the whole universe.
        probe = yf.download(tickers=[tickers[0]], start=start, end=end, auto_adjust=True,
                            progress=False, threads=False, timeout=15)
        if probe.empty:
            raise RuntimeError("yfinance: réponse de contrôle vide (réseau, fournisseur ou date indisponible).")
        prices, missing = fetch_prices(tickers, start, end)
        prices = prices[prices.date.le(day)].copy()
        if refresh_outcomes:
            # Outcomes depend only on target OHLC and the recorded q. A delayed VIX
            # or a subsequently replaced model must not block observing an old signal.
            result = associate_results(prices, archive)
            result.to_csv(folder / "signals_with_results.csv", index=False)
            source = folder / f"outcome_prices_{day:%Y-%m-%d}.parquet"
            if not source.exists():
                prices.to_parquet(source, index=False)
            observed = result[result.signal_kind.eq("prospective") & result.result_status.eq("observed")]
            state.update(status="pending" if result.result_status.eq("pending").any() else "observed",
                signals=len(result), model_sha256=existing.model_sha256.iloc[0],
                prospective_sessions_observed=int(observed.target_date.nunique()), missing_tickers=missing,
                generated_at_utc=existing.generated_at_utc.min().isoformat())
            (folder / "status.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
            print(json.dumps(state, indent=2))
            return state
        market = fetch_market(start, end).dropna(subset=["sp500", "vix"])
        market = market[market.date.le(day)].copy()
        if market.empty or market.date.max() != day:
            raise ValueError("Les données de marché n'atteignent pas la dernière séance clôturée.")
        dataset, exclusions = prepare_dataset(prices, market)
        rows = dataset[dataset.date.eq(day)].dropna(subset=FEATURES)
        if rows.empty:
            raise ValueError("Aucun titre admissible sur la dernière séance clôturée.")
        # Fresh snapshots are separated by signal session; past downloaded snapshots are preserved.
        data_dir = folder / f"snapshot_{day:%Y-%m-%d}"
        data_dir.mkdir(exist_ok=True)
        for name, frame in [("prices", prices), ("market", market), ("risk_dataset", dataset)]:
            destination = data_dir / f"{name}.parquet"
            if not destination.exists():
                frame.to_parquet(destination, index=False)
        exclusions.to_csv(folder / "latest_exclusions.csv", index=False)
        model_dir = selected_model()
        bundle, metadata = load_bundle(model_dir / "latest.joblib", model_dir / "latest.json")
        if refresh_outcomes:
            result = associate_results(prices, archive)
        else:
            issued = issue_signals(rows, bundle, metadata, archive_path=archive, signal_kind="prospective")
            result = associate_results(prices, archive, signal_ids=issued.signal_id.tolist())
        result.to_csv(folder / "signals_with_results.csv", index=False)
        observed = result[result.result_status.eq("observed")]
        state.update(status="pending" if result.result_status.eq("pending").any() else "observed",
            signals=len(result), admissible_actions=len(rows), missing_tickers=missing,
            model_sha256=metadata["model_sha256"],
            prospective_sessions_observed=int(observed.target_date.nunique()),
            generated_at_utc=result.generated_at_utc.min().isoformat() if len(result) else None)
        profile = {"dataset": str(data_dir / "risk_dataset.parquet"), "prices": str(data_dir / "prices.parquet"),
                   "models": str(model_dir), "reports": str(model_dir.parent), "archive": str(archive),
                   "notice": "Suivi prospectif réel — nouveau modèle de l'étape 5. Résultats publiés après clôture et disponibilité des cours."}
        (OUTPUT / "runtime_prospective.json").write_text(json.dumps(profile, indent=2), encoding="utf-8")
    except Exception as exc:
        state.update(status="blocked", reason=str(exc))
        (folder / "status.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
        print(json.dumps(state, indent=2))
        raise
    (folder / "status.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    print(json.dumps(state, indent=2))
    return state


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh-outcomes", action="store_true")
    args = parser.parse_args()
    run(args.refresh_outcomes)
