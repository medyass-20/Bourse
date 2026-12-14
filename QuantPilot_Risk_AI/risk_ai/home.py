"""Read-only home screen sources and calendar-exact adjusted close comparisons."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATASET_PATH, FEATURES, PRICES_PATH, PROJECT_DIR, REPORTS_DIR
from .presentation import read_archive
from .session_calendar import _nyse_schedule, session_date, session_pair
from .batch_replay import default_models_dir, signal_session


def completed_session(now=None):
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    if now.tzinfo is None:
        raise ValueError("Horloge UTC explicite requise.")
    schedule = _nyse_schedule(now.year)
    closed = schedule.loc[pd.to_datetime(schedule.close, utc=True).le(now)]
    return closed.date.max()


def market_snapshot(prices, day, tickers=None):
    """Never substitute an earlier observed row for the preceding market session."""
    day = session_date(day)
    previous, _ = signal_session(day)
    prices = prices.loc[prices.date.le(day)].copy()
    closes = prices.pivot(index="date", columns="ticker", values="close").sort_index().tail(60)
    closes = closes.where(np.isfinite(closes) & closes.gt(0))
    universe = sorted(set(prices.ticker) | set(tickers or []))
    current = closes.reindex(index=[day], columns=universe).iloc[0]
    prior = closes.reindex(index=[previous], columns=universe).iloc[0]
    current = current.where(np.isfinite(current) & current.gt(0))
    prior = prior.where(np.isfinite(prior) & prior.gt(0))
    change = (100 * (current / prior - 1)).replace([np.inf, -np.inf], np.nan)
    snapshot = pd.DataFrame({"ticker": universe, "close": current.to_numpy(),
        "previous_close": prior.to_numpy(), "change_pct": change.to_numpy(),
        "trend": [closes[t].dropna().tail(7).tolist() if t in closes else [] for t in universe]})
    snapshot.attrs.update(date=day, previous_date=previous)
    return snapshot, closes


def _read_prices(path):
    prices = pd.read_parquet(path, columns=["date", "ticker", "close"])
    prices["date"] = pd.to_datetime(prices.date)
    return prices


def _historical_spec(runtime):
    # An explicitly selected demo profile remains usable, including temporary test copies.
    if "DEMONSTRATION" in runtime.get("notice", ""):
        return runtime
    path = REPORTS_DIR / "step6_final/runtime_demo.json"
    spec = json.loads(path.read_text(encoding="utf-8"))
    return {**runtime, **{key: Path(value) if Path(value).is_absolute() else (path.parent / value).resolve()
                         for key, value in spec.items() if key in ["prices", "dataset", "archive", "models", "reports"]}}


def _signal_data(paths, day):
    for path in dict.fromkeys(paths):
        if path.is_file():
            data = pd.read_parquet(path)
            data["date"] = pd.to_datetime(data.date)
            if {"date", "ticker", *FEATURES}.issubset(data.columns) and data.date.eq(day).any():
                return data
    return pd.DataFrame(columns=["date", "ticker", *FEATURES])


def home_context(runtime, historical=False, now=None):
    """Read published signals only; this function cannot generate or archive a forecast."""
    spec = _historical_spec(runtime) if historical else runtime
    latest_closed = completed_session(now)
    if historical:
        signals = read_archive(spec["archive"]) if spec["archive"].is_file() else pd.DataFrame()
        if not signals.empty:
            signals = signals.loc[signals.signal_date.eq(signals.signal_date.max())].copy()
        day = signals.signal_date.iloc[0] if not signals.empty else None
        prices_path = spec["prices"]
        prices = _read_prices(prices_path) if prices_path.is_file() else pd.DataFrame(columns=["date", "ticker", "close"])
        reports = spec["reports"]
    else:
        demo = REPORTS_DIR / "step6_final/demo/signals.sqlite3"
        daily = spec.get("daily_followup") and spec["archive"] is not None
        archives = [] if daily else [REPORTS_DIR / "step6_final/prospective/signals.sqlite3"]
        if spec["archive"] is not None and spec["archive"].resolve() != demo.resolve() and "DEMONSTRATION" not in spec.get("notice", ""):
            archives.insert(0, spec["archive"])
        frames = [read_archive(path) for path in dict.fromkeys(archives) if path.is_file()]
        frames = [frame.loc[frame.signal_kind.eq("prospective")] for frame in frames if not frame.empty]
        signals = pd.concat(frames, ignore_index=True).drop_duplicates("signal_id") if frames else pd.DataFrame()
        # The archive is the publication record. Ignore snapshots left by an interrupted cycle.
        if daily:
            days = (sorted(signals.loc[signals.signal_date.le(latest_closed), "signal_date"].unique(), reverse=True)
                    if not signals.empty else [])
            candidates = [spec["archive"].parent / f"snapshot_{day:%Y-%m-%d}/prices.parquet" for day in days]
            candidates.append(spec["prices"])
        else:
            candidates = [*sorted((REPORTS_DIR / "step6_final/prospective").glob("snapshot_*/prices.parquet"),
                                  reverse=True), PRICES_PATH]
            if "DEMONSTRATION" not in spec.get("notice", ""):
                candidates.append(spec["prices"])
        choices = []
        for path in dict.fromkeys(candidates):
            if not path.is_file():
                continue
            frame = _read_prices(path)
            available = frame.loc[frame.date.le(latest_closed) & np.isfinite(frame.close) & frame.close.gt(0)]
            if not available.empty:
                last = available.date.max()
                choices.append((last, int(available.date.eq(last).sum()), path, frame))
                if daily:
                    break
        if choices:
            day, _, prices_path, prices = max(choices, key=lambda value: value[:2])
        else:
            day, prices_path = None, spec["prices"]
            prices = pd.DataFrame(columns=["date", "ticker", "close"])
        if not signals.empty:
            signals = signals.loc[signals.target_date.eq(signals.target_date.max())]
            # Do not pool versions in a one-row-per-action home table.
            sha = signals.sort_values("generated_at_utc").model_sha256.iloc[-1]
            signals = signals.loc[signals.model_sha256.eq(sha)].copy()
        reports = default_models_dir().parent
    published_tickers = signals.ticker.tolist() if not signals.empty else None
    snapshot, closes = (market_snapshot(prices, day, published_tickers) if day is not None else
                        (pd.DataFrame(columns=["ticker", "close", "previous_close", "change_pct", "trend"]), pd.DataFrame()))
    signal_day = signals.signal_date.iloc[0] if not signals.empty else None
    signal_prices, signal_folder = prices, prices_path.parent
    if not historical and signal_day is not None:
        snapshots = spec["archive"].parent if daily else REPORTS_DIR / "step6_final/prospective"
        archived_folder = snapshots / f"snapshot_{signal_day:%Y-%m-%d}"
        if (archived_folder / "prices.parquet").is_file():
            signal_folder = archived_folder
            if (signal_folder / "prices.parquet").resolve() != prices_path.resolve():
                signal_prices = _read_prices(signal_folder / "prices.parquet")
    data_paths = [signal_folder / "risk_dataset.parquet", DATASET_PATH]
    if historical or "DEMONSTRATION" not in spec.get("notice", ""):
        data_paths.insert(1, spec["dataset"])
    data = (_signal_data(data_paths, signal_day)
            if signal_day is not None else pd.DataFrame(columns=["date", "ticker", *FEATURES]))
    signal_snapshot, signal_closes = (market_snapshot(signal_prices, signal_day, signals.ticker.tolist()) if signal_day is not None else
                                    (snapshot, closes))
    expected_target = session_pair(latest_closed)["target_date"]
    return {"historical": historical, "quote_date": day, "latest_closed": latest_closed,
            "expected_target": expected_target, "snapshot": snapshot, "closes": closes,
            "signals": signals, "signal_snapshot": signal_snapshot, "signal_closes": signal_closes,
            "data": data, "reports": reports, "prices_path": prices_path}
