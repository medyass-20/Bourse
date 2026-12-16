"""Run one NYSE publication and outcome cycle in a dedicated work directory."""

import argparse
import hashlib
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import pandas as pd

from src.ingestion import fetch_market, fetch_prices, load_tickers

from . import inference
from .__main__ import prepare_dataset
from .config import BOURSE_ROOT
from .input_validation import normalize_market, normalize_prices
from .presentation import read_archive
from .quote_quality import BASIS, confirmed_outcomes, recover_history, resolve_today
from .session_calendar import _nyse_schedule
from .signals import associate_results, issue_signals
from .step5_preparation import verify_preparation
from .step6_followup import current_session, selected_model


def _seed_archive(source, archive):
    if not source.is_file():
        raise FileNotFoundError(source)
    with TemporaryDirectory(dir=archive.parent) as scratch:
        copy = Path(scratch) / archive.name
        with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as original:
            with closing(sqlite3.connect(copy)) as destination:
                original.backup(destination)
        read_archive(copy)
        copy.replace(archive)


def _latest_publication(rows):
    if rows.empty:
        return None
    prospective = rows[rows.signal_kind.eq("prospective")]
    if prospective.empty:
        return None
    latest = prospective[prospective.target_date.eq(prospective.target_date.max())]
    return {
        "J": latest.signal_date.max().date().isoformat(),
        "J_plus_1": latest.target_date.max().date().isoformat(),
        "published_at_utc": latest.archived_at_utc.max().isoformat(),
        "signals": len(latest),
    }


def _save_snapshot(work_dir, day, prices, dataset):
    folder = work_dir / f"snapshot_{day:%Y-%m-%d}"
    folder.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=work_dir) as scratch:
        for name, frame in [("prices.parquet", prices), ("risk_dataset.parquet", dataset)]:
            path = Path(scratch) / name
            frame.to_parquet(path, index=False)
            path.replace(folder / name)


class AwaitingQuotes(Exception):
    """Provider data that must be sampled again, distinct from a pipeline error."""


def _sessions(start, day):
    dates = pd.concat([_nyse_schedule(y).date for y in range(start.year, day.year + 1)])
    return dates[dates.between(start, day)].drop_duplicates().sort_values()


def _confirmed_inputs(raw, tickers, day, state, previous, start, end):
    if len(set(tickers)) != 100:
        raise ValueError("Univers de prévision différent des 100 actions attendues.")
    if raw.empty:
        raise AwaitingQuotes("Aucun cours Yahoo reçu.")
    raw = raw[raw.date.between(start, day) & raw.ticker.isin(tickers)]
    unresolved = sorted((set(state.get("missing_tickers_on_J", [])) |
                         set(state.get("rejected_tickers_on_J", []))) - set(state.get("replacements", {})))
    if unresolved:
        detail = " · " + ", ".join(unresolved) if len(unresolved) <= 6 else ""
        raise AwaitingQuotes(f"Yahoo · OHLCV absents ou incohérents pour {len(unresolved)}/100 "
                             f"actions le {day:%d/%m/%Y}{detail}")
    # A bad bar in an older pending session must not poison the 210-day
    # download forever. Keep the full chart history if it passes validation.
    if state.get("history_issue"):
        raise AwaitingQuotes(state["history_issue"])
    sessions = _sessions(start, day)
    needed = sessions.tail(61)
    raw = raw[raw.date.isin(sessions)]
    try:
        prices = normalize_prices(raw)
    except ValueError:
        try:
            prices = normalize_prices(raw[raw.date.isin(needed)])
        except ValueError as exc:
            raise AwaitingQuotes(f"Historique Yahoo · {exc}") from exc
        state["history_start"] = str(needed.min().date())

    stocks = prices[prices.date.eq(day)].sort_values("ticker")
    missing = sorted(set(tickers) - set(stocks.ticker))
    state.setdefault("missing_tickers_on_J", missing)
    if missing:
        raise AwaitingQuotes(f"Clôtures absentes pour {len(missing)} action(s).")
    if start < day:
        counts = prices[prices.date.isin(needed)].groupby("ticker").size()
        if len(needed) < 61 or counts.ne(61).any() or len(counts) != 100:
            raise AwaitingQuotes("Historique incomplet sur les 61 dernières séances NYSE.")
    state["latest_price_session"] = state["J"]
    try:
        market = fetch_market(start.date().isoformat(), end)
    except (RuntimeError, OSError) as exc:
        raise AwaitingQuotes(f"Indices indisponibles : {exc}") from exc
    if market is None or market.empty or not {"date", "sp500", "vix"}.issubset(market.columns):
        raise AwaitingQuotes("S&P 500 ou VIX indisponible.")
    market = market[market.date.isin(sessions)]
    # Some non-trading dates have a VIX but no S&P 500 quote.
    market = market.dropna(subset=["sp500", "vix"])
    try:
        market = normalize_market(market)
        if not prices.date.isin(market.date).all():
            raise ValueError("Indices incomplets")
    except ValueError:
        short_start = str(needed.min().date())
        try:
            market = normalize_market(market[market.date.isin(needed)])
            if len(market) != len(needed):
                raise ValueError("Indices incomplets")
        except ValueError:
            if start == day:
                raise AwaitingQuotes("S&P 500 ou VIX incomplet.")
            try:
                fresh = fetch_market(short_start, end)
                if fresh is None or not {"date", "sp500", "vix"}.issubset(fresh.columns):
                    raise ValueError("Réponse incomplète")
                market = normalize_market(fresh[fresh.date.isin(needed)])
                if len(market) != len(needed):
                    raise ValueError("Séance manquante")
            except (ValueError, OSError, RuntimeError) as exc:
                raise AwaitingQuotes(f"S&P 500 ou VIX incomplet · {exc}") from exc
            state["market_retry"] = True
        prices = prices[prices.date.isin(needed)]
        state["history_start"] = short_start
    indices = market[market.date.eq(day)][["sp500", "vix"]]
    if len(indices) != 1:
        raise AwaitingQuotes("S&P 500 ou VIX indisponible pour J.")

    # Compare every field of J, independent of provider order and integer dtypes.
    values = stocks[["open", "high", "low", "close", "volume"]].astype(float)
    sample = [state["J"], stocks.ticker.tolist(), values.values.tolist(),
              indices.astype(float).values.tolist(), sorted(state.get("replacements", {}).items())]
    if state.get("market_retry"):
        sample.append(market[["sp500", "vix"]].astype(float).values.tolist())
    if state.get("history_sha256"):
        sample.append(state["history_sha256"])
    digest = hashlib.sha256(json.dumps(sample, allow_nan=False).encode()).hexdigest()
    slot = int(pd.Timestamp(state["checked_at_utc"]).timestamp()) // 300
    state.update(sample_sha256=digest, sample_slot=slot, confirmations=1)
    if not (previous.get("status") == "waiting_for_data"
            and previous.get("J") == state["J"]
            and previous.get("sample_slot") == slot - 1
            and previous.get("sample_sha256") == digest):
        raise AwaitingQuotes("Premier relevé valide ou cours révisés. Confirmation attendue.")
    state["confirmations"] = 2
    state["index_closes"] = {k: float(v) for k, v in indices.iloc[0].items()}
    return prices, market


def _record_available(archive, pending, raw, state, previous, day):
    if pending.empty or raw.empty:
        return
    valid = confirmed_outcomes(raw, pending, day, state, previous)
    if valid.empty:
        return
    result = associate_results(valid, archive, signal_ids=pending.signal_id.tolist())
    observed = result[result.result_status.eq("observed")]
    state["outcomes_added"] = len(observed)
    state["observed_sources"] = {
        f"{row.target_date:%Y-%m-%d}/{row.ticker}":
        state.get("replacements", {}).get(row.ticker, "Yahoo") if row.target_date == day else "Yahoo"
        for row in observed.itertuples()
    }
    for key in state.get("history_recovered", []):
        if key in state["observed_sources"]:
            state["observed_sources"][key] = "Yahoo (requête ciblée)"


def _confirmed_cycle(archive, state, day, pair, previous, pending, tickers, prices, start, end, backup):
    deadline = pair["target_open_at_utc"]
    inputs = None
    if state.get("status") != "already_published" and inference._utc_now() < deadline:
        prices = resolve_today(prices, tickers, day, state, backup)
        prices = recover_history(prices, _sessions(start, day).tail(61), tickers,
                                 day, end, fetch_prices, state)
        try:
            inputs = _confirmed_inputs(prices, tickers, day, state, previous, start, end)
        except AwaitingQuotes as exc:
            state.update(status="waiting_for_data", reason=str(exc))
    if state.get("status") != "already_published" and inference._utc_now() >= deadline:
        state.update(status="window_closed", reason="Ouverture atteinte sans publication.")
        inputs = None

    _record_available(archive, pending, prices, state, previous, day)
    if inputs is None:
        return
    validated, market = inputs
    dataset, _ = prepare_dataset(validated, market)
    rows = dataset[dataset.date.eq(day)]
    if len(rows) != 100 or set(rows.ticker) != set(tickers):
        state.update(status="waiting_for_data", reason="Historique insuffisant pour les 100 actions.")
        return
    _publish(archive, state, day, deadline, validated, dataset, rows)


def _run(archive, state, day, pair, previous=None, backup=None):
    existing = read_archive(archive) if archive.is_file() else pd.DataFrame()
    latest = _latest_publication(existing)
    state["last_published"] = latest
    published = latest is not None and latest["J_plus_1"] == state["J_plus_1"]
    deadline = pair["target_open_at_utc"]
    window_closed = inference._utc_now() >= deadline
    if published:
        state.update(status="already_published", published_at_utc=latest["published_at_utc"])
    elif window_closed:
        state.update(status="window_closed", reason="La prochaine séance a déjà ouvert.")

    pending = existing if existing.empty else existing[
        existing.result_status.eq("pending") & existing.target_close_at_utc.le(inference._utc_now())
    ]
    state.update(outcomes_due=len(pending), outcomes_added=0)
    can_publish = not published and not window_closed
    if not can_publish and pending.empty:
        return

    start = day - pd.Timedelta(days=210)
    tickers = load_tickers(BOURSE_ROOT / "tickers.txt") if can_publish else []
    requested = tickers
    if not pending.empty:
        start = min(start, pending.target_date.min()) if can_publish else pending.target_date.min()
        requested = list(dict.fromkeys([*tickers, *pending.ticker]))
    end = (day + pd.Timedelta(days=1)).date().isoformat()
    try:
        prices, _ = fetch_prices(requested, start.date().isoformat(), end)
    except (ConnectionError, TimeoutError):
        if previous is None:
            raise
        prices = pd.DataFrame(columns=["date", "ticker", "open", "high", "low", "close", "volume"])
    if previous is not None:
        if prices is None:
            prices = pd.DataFrame()
        _confirmed_cycle(archive, state, day, pair, previous, pending, tickers, prices,
                         day - pd.Timedelta(days=210), end, backup)
        return
    if not prices.empty:
        prices = normalize_prices(prices).loc[lambda rows: rows.date.le(day)]
    if not pending.empty and not prices.empty:
        results = associate_results(prices, archive, signal_ids=pending.signal_id.tolist())
        state["outcomes_added"] = int(results.result_status.eq("observed").sum())
    if not can_publish:
        return

    history_start = day - pd.Timedelta(days=210)
    if not prices.empty:
        prices = prices[prices.ticker.isin(tickers) & prices.date.ge(history_start)]
    state["latest_price_session"] = None if prices.empty else prices.date.max().date().isoformat()
    if prices.empty or not prices.date.eq(day).any():
        state.update(status="waiting_for_data", reason="Cours des actions indisponibles pour J.")
        return
    state["missing_tickers_on_J"] = sorted(set(tickers) - set(prices.loc[prices.date.eq(day), "ticker"]))
    try:
        market = fetch_market(history_start.date().isoformat(), end)
    except RuntimeError as exc:
        state.update(status="waiting_for_data", reason=f"Indices de marché indisponibles : {exc}")
        return
    market = market.dropna(subset=["sp500", "vix"])
    if not market.empty:
        market = normalize_market(market).loc[lambda rows: rows.date.le(day)]
    if market.empty or not market.date.eq(day).any():
        state.update(status="waiting_for_data", reason="S&P 500 ou VIX indisponible pour J.")
        return
    dataset, _ = prepare_dataset(prices, market)
    rows = dataset[dataset.date.eq(day)]
    if rows.empty:
        state.update(status="waiting_for_data", reason="Aucun indicateur complet pour J.")
        return

    _publish(archive, state, day, deadline, prices, dataset, rows)


def _publish(archive, state, day, deadline, prices, dataset, rows):
    verify_preparation()
    bundle, metadata = inference.load_bundle(selected_model() / "latest.joblib")
    # Write source data first so committed signals always have a readable snapshot.
    # The daily profile only selects snapshots referenced by published signals.
    _save_snapshot(archive.parent, day, prices, dataset)
    if inference._utc_now() >= deadline:
        state.update(status="window_closed", reason="Ouverture atteinte avant la publication.")
        return
    try:
        issued = issue_signals(rows, bundle, metadata, archive_path=archive, signal_kind="prospective")
    except ValueError as exc:
        if not str(exc).startswith(("Génération prospective refusée:", "Archivage prospectif refusé:")):
            raise
        state.update(status="window_closed", reason=str(exc))
        return
    publication = _latest_publication(issued)
    state.update(status="published", published_at_utc=publication["published_at_utc"],
                 last_published=publication)


def _save_audit(work_dir, state):
    # Independent of the mutable status, preserve missed targets and data lineage.
    folder = work_dir / "cycle_history"
    folder.mkdir(exist_ok=True)
    entry = {k: v for k, v in state.items() if k not in ("outcome_checks", "checks")}
    if state.get("added_tickers") or state["status"] == "published" or state.get("observed_sources"):
        entry["primary"] = "Yahoo"
        entry["basis"] = BASIS
        if state.get("added_tickers") or state["status"] == "published":
            entry["indices"] = {"sp500": "Yahoo", "vix": "Yahoo"}
    with (folder / (state["J_plus_1"] + ".jsonl")).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")


def run(work_dir, seed_archive=None, *, confirm_quotes=False, backup=None, progressive=False):
    confirm_quotes = confirm_quotes or progressive
    work_dir = Path(work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    archive = work_dir / "daily_signals.sqlite3"
    output = work_dir / "daily_status.json"
    # Serialize cycle decisions and state writes without locking the signal database.
    with closing(sqlite3.connect(work_dir / ".daily_cycle.sqlite3", timeout=0)) as lock, lock:
        lock.execute("BEGIN EXCLUSIVE")
        now, day, pair = current_session()
        state = {
            "checked_at_utc": now.isoformat(),
            "J": day.date().isoformat(),
            "J_plus_1": pair["target_date"].date().isoformat(),
            "target_open_at_utc": pair["target_open_at_utc"].isoformat(),
            "published_at_utc": None,
            "last_published": None,
        }
        try:
            if seed_archive is not None and not archive.exists():
                _seed_archive(Path(seed_archive).resolve(), archive)
            previous = None
            if confirm_quotes:
                previous = json.loads(output.read_text(encoding="utf-8")) if output.is_file() else {}
                state["confirmations"] = 0
            if progressive:
                from .progressive import run_progressive
                run_progressive(archive, state, day, pair, previous, backup)
            else:
                _run(archive, state, day, pair, previous, backup)
            if confirm_quotes:
                if state["status"] == "waiting_for_data" and inference._utc_now() >= pair["target_open_at_utc"]:
                    state.update(status="window_closed", reason="Ouverture atteinte sans publication.")
                state["outcomes_pending"] = state["outcomes_due"] - state["outcomes_added"]
                if state["outcomes_pending"] and state["status"] != "waiting_for_data":
                    state["outcome_reason"] = f'{state["outcomes_pending"]} résultat(s) sans cours valides.'
                _save_audit(work_dir, state)
        except Exception as exc:
            state.update(status="error", reason=str(exc))
        with TemporaryDirectory(dir=work_dir) as scratch:
            temporary = Path(scratch) / output.name
            temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            temporary.replace(output)
    return state


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", required=True, type=Path, help="Dossier dédié au cycle.")
    parser.add_argument("--seed-archive", type=Path, help="Archive à copier lors du premier lancement.")
    parser.add_argument("--confirm-quotes", action="store_true",
                        help="Attendre deux relevés identiques sur deux créneaux consécutifs de cinq minutes.")
    parser.add_argument("--progressive", action="store_true",
                        help="Publier les titres confirmés au fil de l'eau avant l'ouverture.")
    args = parser.parse_args(argv)
    import yfinance as yf

    yf.set_tz_cache_location(str(args.work_dir.resolve() / "yfinance_cache"))
    try:
        state = run(args.work_dir, args.seed_archive, confirm_quotes=args.confirm_quotes, progressive=args.progressive)
    except sqlite3.OperationalError as exc:
        parser.exit(1, f"Cycle indisponible : {exc}\n")
    summary = {k: v for k, v in state.items() if k not in ("outcome_checks", "observed_sources", "checks", "requested", "unavailable", "fast_tickers")}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return int(state["status"] == "error")


if __name__ == "__main__":
    raise SystemExit(main())
