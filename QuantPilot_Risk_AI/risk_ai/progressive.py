"""Publish immutable subsets of the daily NYSE universe before the target open."""
from contextlib import contextmanager
import hashlib
import json
import logging

import pandas as pd

from src import ingestion
from . import daily_cycle as dc
from .quote_quality import FIELDS, valid_bars
from .signals import archive_signals

CONFIRM = pd.Timedelta(seconds=90)
RETRY = pd.Timedelta(minutes=5)


class Throttled(Exception):
    pass


def limited(message):
    return any(s in str(message).lower() for s in ("too many requests", "rate limit", "ratelimit", "http 429", "429 "))


class LimitLog(logging.Handler):
    hit = False

    def emit(self, record):
        if limited(record.getMessage()):
            self.hit = True


@contextmanager
def one_attempt():
    """The CLI owns this process. Defer batch retries to systemd, even for swallowed 429s."""
    logger = logging.getLogger("yfinance")
    guard = LimitLog(logging.WARNING)
    original = ingestion._with_retries

    def once(fn):
        try:
            return original(fn, tries=1)
        except RuntimeError as exc:
            if limited(exc):
                raise Throttled from exc
            raise
        finally:
            if guard.hit:
                raise Throttled

    logger.addHandler(guard)
    ingestion._with_retries = once
    try:
        yield
    finally:
        ingestion._with_retries = original
        logger.removeHandler(guard)


def phase(work, state, label):
    path = work / "daily_phase.json"
    tmp = path.with_suffix(".tmp")
    stage = dict(J_plus_1=state["J_plus_1"], phase=label, started=state["checked_at_utc"],
                 at=dc.inference._utc_now().isoformat())
    tmp.write_text(json.dumps(stage), encoding="utf-8")
    tmp.replace(path)
    print(stage["at"], stage["J_plus_1"], label, flush=True)


def sample(state, previous, key, data):
    digest = hashlib.sha256(data).hexdigest()
    now = dc.inference._utc_now()
    prior = previous.get("checks", {}).get(key, {})
    if prior.get("digest") == digest:
        elapsed = (now - pd.Timestamp(prior["at"])).total_seconds()
        if 60 <= elapsed <= 900:
            return True
        if 0 <= elapsed < 60:
            state["checks"][key] = prior
            return False
    state["checks"][key] = {"digest": digest, "at": now.isoformat()}
    return False


def observations(raw, pending, state, previous):
    keys = pending[["target_date", "ticker"]].drop_duplicates().rename(columns={"target_date": "date"})
    bars = valid_bars(raw.merge(keys, on=["ticker", "date"]))
    stable = []
    for row in bars.itertuples():
        key = f"{row.date:%Y-%m-%d}/{row.ticker}"
        source = state["replacements"].get(row.ticker, "Yahoo") if key.startswith(state["J"]) else "Yahoo"
        data = [source, *[float(getattr(row, field)) for field in FIELDS]]
        if sample(state, previous, key, json.dumps(data).encode()):
            stable.append(row.Index)
    return bars.loc[stable]


def market_window(sessions, end):
    try:
        frame = dc.fetch_market(str(sessions.min().date()), end)
        if frame is None or not {"date", "sp500", "vix"}.issubset(frame):
            return None
        frame = frame[frame.date.isin(sessions)]
        # A missing old chart point must not invalidate the model window.
        try:
            return dc.normalize_market(frame)
        except ValueError:
            return dc.normalize_market(frame[frame.date.isin(sessions.tail(61))])
    except (ValueError, RuntimeError, OSError) as exc:
        if limited(exc):
            raise Throttled from exc
        return None


def candidates(raw, market, sessions, requested, state, previous):
    needed = sessions.tail(61)
    reasons = state["unavailable"]
    valid = valid_bars(raw[raw.date.isin(sessions) & raw.ticker.isin(requested)])
    by_name = {name: group.sort_values("date") for name, group in valid.groupby("ticker")}
    common = None
    if market is not None and len(needed) == 61 and needed.isin(market.date).all():
        shared = market[market.date.isin(needed)][["sp500", "vix"]]
        common = shared.to_numpy(dtype="<f8").tobytes()
        state["index_closes"] = shared.iloc[-1].to_dict()
    ready = []
    for name in sorted(requested):
        group = by_name.get(name)
        if group is None or not needed.isin(group.date).all():
            reasons[name] = "Historique OHLCV incomplet ou incohérent"
            continue
        if common is None:
            reasons[name] = "S&P 500 ou VIX absent ou invalide"
            continue
        values = group[group.date.isin(needed)][FIELDS].to_numpy(dtype="<f8")
        source = state["replacements"].get(name, "Yahoo").encode()
        if not sample(state, previous, name, common + values.tobytes() + source):
            reasons[name] = "Confirmation du relevé en attente"
            continue
        # Include only contiguous chart history before the required model window.
        available = sessions.isin(group.date) & sessions.isin(market.date)
        start = sessions[~available].max()
        ready.append(group if pd.isna(start) else group[group.date.gt(start)])
    return pd.concat(ready, ignore_index=True) if ready else None


def publish(archive, state, day, pair, prices, market, issued):
    validated = dc.inference._utc_now()
    close = pair["signal_close_at_utc"]
    state.update(validated_at_utc=validated.isoformat(), seconds_to_validation=(validated-close).total_seconds())
    phase(archive.parent, state, "Calcul des prévisions")
    dataset, _ = dc.prepare_dataset(prices, market)
    rows = dataset[dataset.date.eq(day)]
    for ticker in set(prices.ticker) - set(rows.ticker):
        state["unavailable"][ticker] = "Indicateurs incomplets"
    if rows.empty or dc.inference._utc_now() >= pair["target_open_at_utc"]:
        return
    dc.verify_preparation()
    bundle, metadata = dc.inference.load_bundle(dc.selected_model() / "latest.joblib")
    if not issued.empty and not issued.model_sha256.eq(metadata["model_sha256"]).all():
        raise ValueError("Le modèle a changé pendant la séance.")
    print(f"{len(rows)} titres · 22 indicateurs · modèle {metadata['model_sha256']}", flush=True)
    try:
        signals = dc.inference.predict_frame(rows, bundle, metadata, signal_kind="prospective")
        phase(archive.parent, state, "Publication")
        frames = []
        for frame, file in [(prices, "prices.parquet"), (dataset, "risk_dataset.parquet")]:
            group = frame[frame.ticker.isin(rows.ticker)]
            if not issued.empty:
                old = pd.read_parquet(archive.parent / f"snapshot_{day:%Y-%m-%d}" / file)
                keep = old[old.ticker.isin(issued.ticker)]
                if set(keep[keep.date.eq(day)].ticker) != set(issued.ticker):
                    raise ValueError("Instantané incomplet pour les signaux déjà publiés.")
                group = pd.concat([keep, group], ignore_index=True)
            frames.append(group)
        dc._save_snapshot(archive.parent, day, *frames)
        added = archive_signals(signals, archive_path=archive)
    except ValueError as exc:
        if not str(exc).startswith(("Génération prospective refusée:", "Archivage prospectif refusé:")):
            raise
        return
    at = added.archived_at_utc.max()
    state.update(added_tickers=sorted(added.ticker), published_at_utc=at.isoformat(),
                 seconds_to_publication=(at-close).total_seconds(),
                 seconds_validation_to_publication=(at-validated).total_seconds(), confirmations=2)
    state["last_published"] = dc._latest_publication(added)
    state["last_published"]["signals"] += len(issued)
    for name in added.ticker:
        del state["unavailable"][name]


def collect(archive, state, previous, day, pair, issued, pending, wanted, backup):
    phase(archive.parent, state, "Collecte des cours")
    sessions = dc._sessions(day - pd.Timedelta(days=210), day)
    start = sessions.min() if wanted else pending.target_date.min()
    if not pending.empty:
        start = min(start, pending.target_date.min())
    end = str((day + pd.Timedelta(days=1)).date())
    requested = wanted | (set(pending.ticker) if not pending.empty else set())
    state["requested"] = sorted(requested)
    try:
        raw, _ = dc.fetch_prices(sorted(requested), str(start.date()), end)
    except (OSError, RuntimeError) as exc:
        if limited(exc):
            raise Throttled from exc
        raw = None
    if raw is None or raw.empty:
        for name in wanted:
            state["unavailable"][name] = "Clôture Yahoo absente"
        return
    raw = dc.resolve_today(raw, requested, day, state, backup)
    rejected = set(state["missing_tickers_on_J"] + state["rejected_tickers_on_J"]) - set(state["replacements"])
    absent = set(raw.loc[raw.date.eq(day) & raw.close.isna(), "ticker"])
    for name in wanted & rejected:
        no_close = name in absent or name in state["missing_tickers_on_J"]
        state["unavailable"][name] = "Clôture Yahoo absente" if no_close else "OHLCV Yahoo incohérents"
    wanted = wanted - rejected
    if wanted:
        raw = dc.recover_history(raw, sessions.tail(61), sorted(wanted), day, end, dc.fetch_prices, state)
    phase(archive.parent, state, "Validation")
    dc._record_available(archive, pending, raw, state, previous, day)
    if not wanted or dc.inference._utc_now() >= pair["target_open_at_utc"]:
        return
    phase(archive.parent, state, "Collecte des cours")
    market = market_window(sessions, end)
    phase(archive.parent, state, "Validation")
    prices = candidates(raw, market, sessions, wanted, state, previous)
    if prices is not None:
        publish(archive, state, day, pair, prices, market, issued)


def run_progressive(archive, state, day, pair, previous, backup):
    existing = dc.read_archive(archive) if archive.is_file() else pd.DataFrame()
    now = dc.inference._utc_now()
    deadline = pair["target_open_at_utc"]
    pending = issued = existing
    if not existing.empty:
        issued = existing[existing.signal_kind.eq("prospective") & existing.target_date.eq(pair["target_date"])]
        pending = existing[existing.result_status.eq("pending") & existing.target_close_at_utc.le(now)]
    universe = set(dc.load_tickers(dc.BOURSE_ROOT / "tickers.txt"))
    names = set(issued.ticker) if not issued.empty else set()
    if len(universe) != 100 or len(names) != len(issued) or names - universe:
        raise ValueError("Univers ou archive quotidienne incohérente.")
    if previous.get("J") != state["J"]:
        previous = {k: previous[k] for k in ("limits", "limited_until") if k in previous}
    missing = universe - names
    reasons = {t: previous.get("unavailable", {}).get(t, "Cours à confirmer") for t in sorted(missing)}
    state.update(progressive=True, last_published=dc._latest_publication(existing), unavailable=reasons,
                 published_count=len(names), added_tickers=[], checks={}, outcomes_due=len(pending),
                 outcomes_added=0, close_at_utc=pair["signal_close_at_utc"].isoformat())
    if names:
        state["published_at_utc"] = issued.archived_at_utc.max().isoformat()
    wanted = missing if now < deadline else set()
    # Fast confirmation only re-reads instruments with valid first observations.
    fast = set(previous.get("fast_tickers", []))
    if fast and now <= pd.Timestamp(previous["retry_at_utc"]) + pd.Timedelta(seconds=60):
        wanted = wanted & fast
        if not pending.empty:
            pending = pending[pending.ticker.isin(fast)]
    if wanted or not pending.empty:
        if previous.get("limited_until") and now < pd.Timestamp(previous["limited_until"]):
            state.update(limited_until=previous["limited_until"], limits=previous["limits"])
        else:
            try:
                with one_attempt():
                    collect(archive, state, previous, day, pair, issued, pending, wanted, backup)
            except Throttled:
                count = previous.get("limits", 0) + 1
                delay = min(60, 5 * 2 ** min(count-1, 4))
                until = dc.inference._utc_now() + pd.Timedelta(minutes=delay)
                state.update(limits=count, limited_until=until.isoformat(), checks={})
    now = dc.inference._utc_now()
    state["published_count"] = 100 - len(reasons)
    due = state["outcomes_due"] > state["outcomes_added"]
    if not reasons:
        state["status"] = "published" if state["added_tickers"] else "already_published"
    elif now >= deadline:
        state.update(status="window_closed", reason="Ouverture atteinte. Aucune publication supplémentaire.")
    else:
        state.update(status="partial" if state["published_count"] else "waiting_for_data",
                     reason=" · ".join(sorted(set(reasons.values()))))
    if state.get("limited_until"):
        state["reason"] = "Yahoo limite les requêtes. Reprise différée."
        for name in reasons:
            reasons[name] = state["reason"]
    if (reasons and now < deadline) or due:
        retry = now + RETRY
        if state.get("limited_until"):
            retry = pd.Timestamp(state["limited_until"])
        elif state["checks"] and not fast:
            state["fast_tickers"] = sorted({k.split("/")[-1] for k in state["checks"]})
            retry = now + CONFIRM
            if now + pd.Timedelta(seconds=75) < deadline <= retry:
                retry = now + pd.Timedelta(seconds=60)
        if reasons and now < deadline:
            retry = min(retry, deadline)
        state["retry_at_utc"] = retry.ceil("s").isoformat()
    if state["checks"] and not state["confirmations"]:
        state["confirmations"] = 1
