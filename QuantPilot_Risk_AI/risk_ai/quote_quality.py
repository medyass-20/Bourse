"""Validation shared by prospective batches and delayed observations."""
import hashlib
import json

import pandas as pd

from .input_validation import PRICE_COLUMNS, normalize_prices

FIELDS = ["open", "high", "low", "close", "volume"]
BASIS = "yahoo-adjusted-ohlc/split-volume"


def valid_bars(frame):
    """Reject both copies of a duplicate. Never infer a price from another field."""
    if frame.empty or not set(PRICE_COLUMNS).issubset(frame.columns):
        return pd.DataFrame(columns=PRICE_COLUMNS)
    frame = frame.loc[~frame.duplicated(["ticker", "date"], keep=False)]
    if frame.empty:
        return frame
    try:
        valid = normalize_prices(frame)
    except ValueError:
        if len(frame) == 1:
            return frame.iloc[:0]
        # Isolate the affected rows with the same checks as the model inputs.
        mid = len(frame) // 2
        left, right = valid_bars(frame.iloc[:mid]), valid_bars(frame.iloc[mid:])
        if left.empty or right.empty:
            return right if left.empty else left
        return pd.concat([left, right], ignore_index=True)
    return valid.loc[valid.volume.gt(0)]


def resolve_today(raw, tickers, day, state, backup=None):
    """Only an explicitly qualified adapter may supply a complete replacement bar."""
    today = raw[raw.date.eq(day)] if not raw.empty else pd.DataFrame(columns=PRICE_COLUMNS)
    valid = valid_bars(today)
    missing = sorted(set(tickers) - set(today.ticker))
    rejected = sorted((set(tickers) & set(today.ticker)) - set(valid.ticker))
    state.update(missing_tickers_on_J=missing, rejected_tickers_on_J=rejected,
                 replacements={})
    needed = sorted(set(missing + rejected))
    if not needed or backup is None or backup.basis != BASIS:
        return raw
    try:
        other = backup.fetch(needed, day)
    except (OSError, RuntimeError):
        return raw
    if other is None or other.empty:
        return raw
    candidate = valid_bars(other)
    candidate = candidate[candidate.date.eq(day) & candidate.ticker.isin(needed)]
    # Missing bars need independent adjustment evidence from the adapter.
    # If Yahoo has a closing print, require agreement within a cent.
    for row in candidate.itertuples():
        old = today[today.ticker.eq(row.ticker)]
        closes = pd.to_numeric(old.close, errors="coerce").dropna()
        if len(old) > 1 or (len(closes) and abs(float(closes.iloc[0]) - row.close) > 0.010001):
            continue
        state["replacements"][row.ticker] = backup.name
    used = set(state["replacements"])
    if not used:
        return raw
    if raw.empty:
        return candidate
    keep = raw[~(raw.date.eq(day) & raw.ticker.isin(used))]
    return pd.concat([keep, candidate[candidate.ticker.isin(used)]], ignore_index=True)


def confirmed_outcomes(raw, pending, day, state, previous):
    """Older sessions are independent of today's universe, indices and publication."""
    if state.get("progressive"):
        from .progressive import observations
        return observations(raw, pending, state, previous)
    keys = pending[["target_date", "ticker"]].drop_duplicates().rename(columns={"target_date": "date"})
    valid = valid_bars(raw.merge(keys, on=["ticker", "date"], how="inner"))
    if valid.empty:
        return valid
    current = valid.date.eq(day)
    # After the deadline each still-missing Yahoo result can be saved immediately.
    # A late fallback must never bypass the confirmation requirement.
    if state.get("status") in ("window_closed", "already_published"):
        return valid[~current | ~valid.ticker.isin(state.get("replacements", {}))]
    slot = int(pd.Timestamp(state["checked_at_utc"]).timestamp()) // 300
    prior = previous.get("outcome_checks", {})
    if previous.get("J") != state["J"] or previous.get("outcome_slot") != slot - 1:
        prior = {}
    checks, stable = {}, []
    for row in valid[current].itertuples():
        source = state["replacements"].get(row.ticker, "Yahoo")
        data = [source, *[float(getattr(row, field)) for field in FIELDS]]
        checks[row.ticker] = hashlib.sha256(json.dumps(data).encode()).hexdigest()
        if checks[row.ticker] == prior.get(row.ticker):
            stable.append(row.ticker)
    state.update(outcome_checks=checks, outcome_slot=slot)
    return valid[~current | valid.ticker.isin(stable)]


def recover_history(raw, sessions, tickers, day, end, fetch_prices, state):
    """Re-query only gaps in the model window, never borrowing a different day."""
    if raw.empty or not tickers:
        return raw
    history = sessions[sessions.lt(day)]
    if history.empty:
        return raw
    keys = ["date", "ticker"]
    subset = raw[raw.date.isin(history) & raw.ticker.isin(tickers)]
    valid = valid_bars(subset).set_index(keys)
    expected = pd.MultiIndex.from_product([history, tickers], names=keys)
    gaps = expected.difference(valid.index)
    if gaps.empty:
        return raw
    # Same Yahoo adjustment basis and end date as the primary download.
    # The shortened request also covers trades since the missing date.
    names = sorted(set(gaps.get_level_values("ticker")))
    start = gaps.get_level_values("date").min().date().isoformat()
    try:
        fresh, _ = fetch_prices(names, start, end)
    except (ConnectionError, TimeoutError):
        fresh = None
    patches = []
    if fresh is not None and not fresh.empty:
        fixes = valid_bars(fresh[fresh.ticker.isin(names) & fresh.date.isin(history)]).set_index(keys)
        patches = gaps.intersection(fixes.index)
    remaining = gaps.difference(patches)
    if len(remaining):
        first, symbol = remaining[0]
        state["history_issue"] = (
            f"Historique Yahoo · {len(remaining)} cours à vérifier, dont {symbol} le {first:%d/%m/%Y}."
        )
    if not len(patches):
        return raw
    fixes = fixes.loc[patches].sort_index()
    state["history_recovered"] = [f"{d:%Y-%m-%d}/{t}" for d, t in fixes.index]
    state["history_sha256"] = hashlib.sha256(json.dumps(
        [state["history_recovered"], fixes[FIELDS].astype(float).values.tolist()],
        allow_nan=False).encode()).hexdigest()
    keep = ~pd.MultiIndex.from_frame(raw[keys]).isin(patches)
    return pd.concat([raw.loc[keep], fixes.reset_index()], ignore_index=True)
