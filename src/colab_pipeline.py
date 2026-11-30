"""Pipeline Colab CPU pour l'experience ouverture -> cloture de J+1.

Ce module ne lance rien a l'import. Le notebook ``train_model.ipynb`` appelle
explicitement les fonctions d'audit, de validation, de reentrainement final et
de classement quotidien. Les ecritures de checkpoints sont atomiques et un
fichier DONE.json, ecrit en dernier, est le seul marqueur de completion.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any

import exchange_calendars as xc
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src import features as feature_engine


FEATURES = feature_engine.feature_columns("full")
RANKED_FEATURES = [c for c in FEATURES if c.endswith("_rk")]
TARGET_VERSION = "next_session_open_to_close_v2"
PRICE_BASIS = "yfinance auto_adjust=True: open et close ajustes sur la meme base"
MIN_CONTIGUOUS_SESSIONS = 61  # beta 60 = 60 rendements, donc 61 clotures.
HISTORICAL_REFERENCE = 0.4132  # repere seulement: ancienne cible top 30 % close-to-close.

RULES = {
    "momentum_20": "ret_20_rk",
    "amplitude": "range_1_rk",
    "volatilite_20": "vol_20_rk",
    "beta_60": "beta_60_rk",
}
LOGISTIC_GRID = (
    {"C": 0.1, "class_weight": "balanced"},
    {"C": 1.0, "class_weight": "balanced"},
)
RANKER_GRID = (
    {"num_leaves": 15, "min_child_samples": 40, "reg_lambda": 1.0},
    {"num_leaves": 31, "min_child_samples": 80, "reg_lambda": 5.0},
)
FOLD_METHODS = (*RULES, "logistique", "ranker")
JOB_FILES = {"predictions.parquet", "daily_metrics.parquet", "metadata.json"}
MODEL_FILES = {"model.joblib", "preprocessing.joblib", "estimator.joblib", "metadata.json"}


@dataclass(frozen=True)
class TradingCosts:
    buy_fee_bps: float = 0.0
    buy_slippage_bps: float = 0.0
    sell_fee_bps: float = 0.0
    sell_slippage_bps: float = 0.0
    hypothetical: bool = True

    def validate(self) -> None:
        values = [self.buy_fee_bps, self.buy_slippage_bps,
                  self.sell_fee_bps, self.sell_slippage_bps]
        if not all(np.isfinite(values)) or any(x < 0 for x in values):
            raise ValueError("Les frais et slippages doivent etre finis et positifs ou nuls.")
        if self.buy_rate >= 1 or self.sell_rate >= 1:
            raise ValueError("Les couts par cote doivent etre inferieurs a 10 000 points de base.")

    @property
    def buy_rate(self) -> float:
        return (self.buy_fee_bps + self.buy_slippage_bps) / 10_000

    @property
    def sell_rate(self) -> float:
        return (self.sell_fee_bps + self.sell_slippage_bps) / 10_000


def _jsonable(value: Any) -> Any:
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return str(pd.Timestamp(value))
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _canonical(value: Any) -> str:
    return json.dumps(_jsonable(value), sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"))


def _fingerprint(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_hashes(panel_path: Path, prices_path: Path, market_path: Path) -> dict[str, str]:
    return {name: sha256_file(Path(path)) for name, path in {
        "panel": panel_path, "prices": prices_path, "market": market_path,
    }.items()}


def _atomic_bytes(path: Path, payload: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)


def _atomic_json(path: Path, value: Any) -> None:
    _atomic_bytes(Path(path), json.dumps(_jsonable(value), indent=2,
                       ensure_ascii=False).encode("utf-8"))


def _atomic_parquet(path: Path, frame: pd.DataFrame) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".parquet")
    os.close(fd)
    try:
        frame.to_parquet(tmp_name, index=False)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)


def _atomic_joblib(path: Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".joblib")
    os.close(fd)
    try:
        joblib.dump(value, tmp_name)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)


def _normalise_keys(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    out = frame.copy()
    if not {"date", "ticker"}.issubset(out.columns):
        raise ValueError(f"{name}: colonnes date et ticker requises")
    out["date"] = pd.to_datetime(out["date"], errors="raise").dt.normalize()
    out["ticker"] = out["ticker"].astype("string").str.strip().str.upper()
    if out[["date", "ticker"]].isna().any().any() or out["ticker"].eq("").any():
        raise ValueError(f"{name}: date ou ticker vide")
    if out.duplicated(["date", "ticker"]).any():
        raise ValueError(f"{name}: doublons (date, ticker)")
    return out


def _market_dates(market: pd.DataFrame) -> pd.DatetimeIndex:
    if "date" not in market:
        raise ValueError("market: colonne date manquante")
    dates = pd.DatetimeIndex(pd.to_datetime(market["date"], errors="raise").dt.normalize())
    if dates.empty or dates.hasnans or dates.duplicated().any() or not dates.is_monotonic_increasing:
        raise ValueError("market: dates absentes, dupliquees ou non triees")
    return dates


def _exchange_sessions(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    calendar = xc.get_calendar("XNYS", start=start, end=end + pd.Timedelta(days=14))
    return pd.DatetimeIndex(calendar.sessions).tz_localize(None)


def _next_session_map(market_dates: pd.DatetimeIndex) -> dict[pd.Timestamp, pd.Timestamp]:
    return dict(zip(market_dates[:-1], market_dates[1:]))


def quote_continuity(prices: pd.DataFrame, market_dates: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compte les seances consecutives et liste les trous par ticker."""
    p = _normalise_keys(prices, "prices").sort_values(["ticker", "date"]).copy()
    positions = pd.Series(np.arange(len(market_dates)), index=market_dates)
    p["session_pos"] = p["date"].map(positions)
    if p["session_pos"].isna().any():
        examples = p.loc[p["session_pos"].isna(), "date"].drop_duplicates().head().tolist()
        raise ValueError(f"prices: dates absentes du calendrier market, exemples {examples}")
    step = p.groupby("ticker", sort=False)["session_pos"].diff()
    new_segment = step.ne(1)
    p["segment"] = new_segment.groupby(p["ticker"]).cumsum()
    p["consecutive_sessions"] = p.groupby(["ticker", "segment"], sort=False).cumcount() + 1
    holes = p.loc[step.gt(1), ["ticker", "date", "session_pos"]].copy()
    holes["previous_date"] = p.groupby("ticker", sort=False)["date"].shift(1).loc[holes.index]
    holes["missing_sessions"] = step.loc[holes.index].astype(int) - 1
    return p[["date", "ticker", "segment", "consecutive_sessions"]], holes[
        ["ticker", "previous_date", "date", "missing_sessions"]]


def _validate_schema(panel: pd.DataFrame | None, prices: pd.DataFrame, market: pd.DataFrame) -> None:
    missing_panel = sorted(set(["date", "ticker", *FEATURES]) - set(panel.columns)) if panel is not None else []
    missing_prices = sorted(set(["date", "ticker", "open", "high", "low", "close", "volume"])
                            - set(prices.columns))
    missing_market = sorted(set(["date", "sp500", "vix"]) - set(market.columns))
    if missing_panel:
        raise ValueError(f"panel: colonnes manquantes {missing_panel}")
    if missing_prices:
        raise ValueError(f"prices: colonnes manquantes {missing_prices}")
    if missing_market:
        raise ValueError(f"market: colonnes manquantes {missing_market}")
    if prices.empty or (panel is not None and panel.empty):
        raise ValueError("prices et panel doivent contenir au moins une ligne.")
    if len(FEATURES) != 24:
        raise AssertionError(f"24 indicateurs attendus, {len(FEATURES)} trouves")
    for name, frame, cols in (("panel", panel, FEATURES),
                              ("prices", prices, ["open", "high", "low", "close", "volume"]),
                              ("market", market, ["sp500", "vix"])):
        if frame is None:
            continue
        for col in cols:
            if not pd.api.types.is_numeric_dtype(frame[col]):
                raise ValueError(f"{name}.{col} doit etre numerique")


def _valid_feature_bars(prices: pd.DataFrame) -> pd.Series:
    fields = ["open", "high", "low", "close", "volume"]
    values = prices[fields].to_numpy(dtype=float, na_value=np.nan)
    upper = prices[["open", "close", "low"]].max(axis=1)
    lower = prices[["open", "close", "high"]].min(axis=1)
    high, low = prices["high"], prices["low"]
    return (np.isfinite(values).all(axis=1) & (values > 0).all(axis=1)
            & (high.ge(upper) | np.isclose(high, upper, rtol=1e-9))
            & (low.le(lower) | np.isclose(low, lower, rtol=1e-9)))


def _prepare_features(prices: pd.DataFrame, market: pd.DataFrame
                      ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DatetimeIndex]:
    """Calcule les mêmes indicateurs, de la première barre du segment à J."""
    market = market.copy()
    if "date" not in market:
        raise ValueError("market: colonne date manquante")
    market["date"] = pd.to_datetime(market["date"], errors="raise").dt.normalize()
    market = market.sort_values("date")
    market_dates = _market_dates(market)
    start = min(market_dates.min(), prices["date"].min())
    end = max(market_dates.max(), prices["date"].max())
    sessions = _exchange_sessions(start, end)
    for name, dates in (("prices", prices["date"]), ("market", market_dates)):
        outside = pd.DatetimeIndex(dates).difference(sessions)
        if len(outside):
            raise ValueError(f"{name}: dates hors calendrier XNYS: {outside[:5].tolist()}")
    context = market.set_index("date")[["sp500", "vix"]].reindex(sessions)
    context = context.where(np.isfinite(context) & context.gt(0)).rename_axis("date").reset_index()
    mf = feature_engine.market_features(context)
    sp500_returns = mf.set_index("date")["sp500_ret_1"]
    bars = prices.loc[_valid_feature_bars(prices)].copy()
    continuity, holes = quote_continuity(bars, sessions)
    bars = bars.merge(continuity, on=["date", "ticker"], validate="one_to_one")
    bars["sp500_ret_1_m"] = bars["date"].map(sp500_returns)
    parts = [
        feature_engine._ticker_features(group.sort_values("date"), ticker)
        for (ticker, _), group in bars.groupby(["ticker", "segment"], sort=False)
        if len(group) >= MIN_CONTIGUOUS_SESSIONS
    ]
    if not parts:
        empty = prices[["date", "ticker"]].iloc[:0].assign(**dict.fromkeys(FEATURES, np.nan))
        return empty, continuity, holes, sessions
    raw = pd.concat(parts, ignore_index=True).merge(mf, on="date", validate="many_to_one")
    columns = feature_engine.TICKER_FEATURES
    finite = np.isfinite(raw[columns + feature_engine.MARKET_FEATURES].to_numpy()).all(axis=1)
    raw = raw.loc[finite].copy()
    raw[RANKED_FEATURES] = raw.groupby("date")[columns].rank(pct=True)
    return raw[["date", "ticker", *FEATURES]], continuity, holes, sessions


def build_open_close_panel(panel: pd.DataFrame, prices: pd.DataFrame,
                           market: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Construit la cible sans reutiliser les 159 164 anciens labels.

    L'univers admissible a J ne depend que des features a J et de la continuite
    passee. Une cible absente a J+1 reste inconnue. Une seance n'est evaluable
    que si toutes les cibles de son univers admissible sont connues.
    """
    p = _normalise_keys(panel, "panel")
    px = _normalise_keys(prices, "prices")
    _validate_schema(p, px, market)
    calculated, continuity, holes, dates = _prepare_features(px, market)
    outside = pd.DatetimeIndex(p["date"]).difference(dates)
    if len(outside):
        raise ValueError(f"Panel : dates hors calendrier des sources : {outside[:5].tolist()}")
    out = p[["date", "ticker"]].merge(calculated, on=["date", "ticker"], how="left",
                                     validate="one_to_one")
    out = out.merge(continuity, on=["date", "ticker"], how="left", validate="one_to_one")
    finite_features = np.isfinite(out[FEATURES].to_numpy()).all(axis=1)
    out["exclusion_at_j"] = np.select(
        [out["consecutive_sessions"].isna(),
         out["consecutive_sessions"].lt(MIN_CONTIGUOUS_SESSIONS), ~finite_features],
        ["barre_j_absente_ou_invalide", "fenetre_traversant_trou_ou_trop_courte",
         "indicateur_manquant_ou_infini"], default="",
    )
    out["eligible_at_j"] = out["exclusion_at_j"].eq("")
    out["target_date"] = out["date"].map(_next_session_map(dates))

    future = px[["date", "ticker", "open", "close"]].rename(columns={
        "date": "target_date", "open": "target_open", "close": "target_close",
    })
    out = out.merge(future, on=["target_date", "ticker"], how="left", validate="many_to_one")
    entry = out["target_open"].to_numpy(dtype=float, na_value=np.nan)
    exit_price = out["target_close"].to_numpy(dtype=float, na_value=np.nan)
    valid = np.isfinite(entry) & np.isfinite(exit_price) & (entry > 0) & (exit_price > 0)
    realized = np.full(len(out), np.nan)
    with np.errstate(over="ignore"):
        realized[valid] = exit_price[valid] / entry[valid] - 1
    out["target_known"] = np.isfinite(realized)
    out["target_return"] = np.where(out["target_known"], realized, np.nan)

    eligible_rows = out["eligible_at_j"]
    day = out.loc[eligible_rows].groupby("date").agg(
        eligible_titles=("ticker", "size"), known_results=("target_known", "sum")
    ).reindex(pd.DatetimeIndex(out["date"].unique(), name="date"), fill_value=0)
    day["unknown_results"] = day["eligible_titles"] - day["known_results"]
    day["true_top5_available"] = day["unknown_results"].eq(0) & day["eligible_titles"].ge(5)
    day["true_top_available"] = day["unknown_results"].eq(0) & day["eligible_titles"].ge(10)
    out = out.merge(day.reset_index(), on="date", how="left", validate="many_to_one")

    out["realized_rank"] = np.nan
    complete = out["eligible_at_j"] & out["true_top5_available"]
    ordered = out.loc[complete, ["date", "ticker", "target_return"]].sort_values(
        ["date", "target_return", "ticker"], ascending=[True, False, True])
    out.loc[ordered.index, "realized_rank"] = ordered.groupby("date").cumcount() + 1
    out["relevance"] = np.where(
        out["realized_rank"].le(5), 2,
        np.where(out["realized_rank"].le(10), 1,
                 np.where(out["realized_rank"].notna(), 0, np.nan)),
    )
    n = out["eligible_titles"].fillna(0)
    top_n = np.ceil(0.30 * n).astype(int)
    out["true_top30"] = out["realized_rank"].le(top_n)
    out["true_bottom30"] = out["realized_rank"].gt(n - top_n) & out["realized_rank"].notna()

    exclusions = Counter(out.loc[~out["eligible_at_j"], "exclusion_at_j"].tolist())
    supervised = complete & out["relevance"].notna()
    supervised_reasons = dict(exclusions)
    supervised_reasons["cible_j1_inconnue"] = int(
        (out["eligible_at_j"] & ~out["target_known"]).sum())
    supervised_reasons["seance_moins_de_5_titres"] = int(
        (out["eligible_at_j"] & out["target_known"] & out["eligible_titles"].lt(5)).sum())
    supervised_reasons["autre_titre_sans_cible_dans_la_seance"] = int(
        (out["eligible_at_j"] & out["target_known"] & out["eligible_titles"].ge(5)
         & ~out["true_top5_available"]).sum())
    supervised_reasons = {key: value for key, value in supervised_reasons.items() if value}
    report = {
        "target": TARGET_VERSION,
        "price_basis": PRICE_BASIS,
        "rows_examined": int(len(out)),
        "sessions_examined": int(out["date"].nunique()),
        "tickers_examined": int(out["ticker"].nunique()),
        "rows_eligible_at_j": int(out["eligible_at_j"].sum()),
        "rows_excluded_at_j": int((~out["eligible_at_j"]).sum()),
        "exclusion_reasons_at_j": dict(exclusions),
        "rows_with_known_target": int((out["eligible_at_j"] & out["target_known"]).sum()),
        "rows_with_unknown_target": int((out["eligible_at_j"] & ~out["target_known"]).sum()),
        "rows_usable_for_supervised_models": int(supervised.sum()),
        "sessions_usable_for_supervised_models": int(out.loc[supervised, "date"].nunique()),
        "rows_excluded_from_supervised_models": int((~supervised).sum()),
        "supervised_exclusion_reasons": supervised_reasons,
        "complete_target_sessions": int(day["true_top_available"].sum()),
        "complete_top5_sessions": int(day["true_top5_available"].sum()),
        "incomplete_target_sessions": int((~day["true_top_available"]).sum()),
        "incomplete_sessions": day.loc[~day["true_top_available"]].reset_index().to_dict("records"),
        "quote_holes": holes.to_dict("records"),
        "ibkr_holes": holes.loc[holes["ticker"].eq("IBKR")].to_dict("records"),
        "old_label_columns_ignored": [c for c in ("label", "excess_ret") if c in panel],
    }
    out = out.sort_values(["date", "ticker"]).reset_index(drop=True)
    out.attrs["prices_history_start"] = px["date"].min().strftime("%Y-%m-%d")
    out.attrs["market_history_start"] = pd.to_datetime(market["date"]).min().strftime("%Y-%m-%d")
    return out, report


def audit_and_prepare(panel_path: Path, prices_path: Path, market_path: Path,
                      verify_feature_recalculation: bool = True,
                      expected_rows: int | None = 263_409) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Charge, affiche l'audit pre-entrainement et retourne le nouveau panel."""
    paths = [Path(panel_path), Path(prices_path), Path(market_path)]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Chemins Drive a corriger (fichiers absents): " + ", ".join(missing))
    panel, prices, market = (pd.read_parquet(path) for path in paths)
    print("=== AUDIT AVANT ENTRAINEMENT ===")
    _validate_schema(panel, prices, market)
    missing_values = {}
    for name, frame in (("panel", panel), ("prices", prices), ("market", market)):
        keys = ["date", "ticker"] if "ticker" in frame else ["date"]
        dates = pd.to_datetime(frame["date"], errors="raise").dt.normalize()
        print(f"{name}: {len(frame):,} lignes, {dates.nunique():,} seances, "
              f"{dates.min()} -> {dates.max()}, {frame.duplicated(keys).sum()} doublons")
        print("Colonnes:", frame.columns.tolist())
        if "ticker" in frame:
            print("Tickers:", frame["ticker"].nunique())
        counts = frame.isna().sum()
        missing_values[name] = counts[counts.gt(0)].to_dict()
    print("Valeurs manquantes:", missing_values)
    if expected_rows is not None and len(panel) != expected_rows:
        raise ValueError(f"Le panel complet attendu contient {expected_rows:,} lignes; "
                         f"{panel_path} en contient {len(panel):,}.")
    print(f"24 indicateurs recalcules; colonnes open/close presentes. Base: {PRICE_BASIS}.")
    prepared, report = build_open_close_panel(panel, prices, market)

    if verify_feature_recalculation:
        audit_date = prepared.loc[prepared.eligible_at_j, "date"].max()
        if pd.isna(audit_date):
            raise ValueError("Aucune seance admissible apres recalcul des indicateurs.")
        px_day = _normalise_keys(prices, "prices")
        market_day = market.assign(date=pd.to_datetime(market.date).dt.normalize())
        actual = prepared.loc[prepared.date.eq(audit_date) & prepared.eligible_at_j]
        reference = _daily_feature_batch(px_day, market_day, audit_date)
        pd.testing.assert_frame_equal(
            actual.set_index("ticker")[FEATURES].sort_index(),
            reference.set_index("ticker")[FEATURES].sort_index(),
            check_dtype=False, check_index_type=False, check_exact=False, rtol=1e-7, atol=1e-9)
        print(f"Coherence historique/quotidien validee pour les 24 indicateurs au {audit_date.date()}.")

    report["source_sha256"] = source_hashes(*paths)
    report["missing_values"] = missing_values
    print("Lignes examinees / admissibles / exclues:", report["rows_examined"],
          report["rows_eligible_at_j"], report["rows_excluded_at_j"])
    print("Motifs d'exclusion a J:", report["exclusion_reasons_at_j"])
    print("Cibles connues / inconnues:", report["rows_with_known_target"],
          report["rows_with_unknown_target"])
    print("Lignes / seances utilisables par les modeles supervises:",
          report["rows_usable_for_supervised_models"],
          report["sessions_usable_for_supervised_models"])
    print("Lignes exclues des modeles supervises et motifs:",
          report["rows_excluded_from_supervised_models"],
          report["supervised_exclusion_reasons"])
    print("Seances evaluables Top 5:", report["complete_top5_sessions"])
    print("Seances evaluables Top 10 / vrai Top 10 impossible:", report["complete_target_sessions"],
          report["incomplete_target_sessions"])
    if report["ibkr_holes"]:
        print("Trous IBKR detectes:", report["ibkr_holes"])
    if report["incomplete_sessions"]:
        print("Seances au vrai Top K non etablissable (apercu):",
              report["incomplete_sessions"][:10])
    return prepared, report


def chronological_folds(data: pd.DataFrame, reserve_test: bool = True) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Reprend quatre validations annuelles puis, si demande, un test annuel."""
    dates = pd.DatetimeIndex(data["date"].unique()).sort_values()
    if len(dates) < 6:
        raise ValueError("Historique insuffisant")
    end = dates[-1] + pd.Timedelta(days=1)
    years = 5 if reserve_test else 4
    bounds = []
    for k in range(years, 0, -1):
        pos = dates.searchsorted(end - pd.DateOffset(years=k))
        if pos >= len(dates):
            raise ValueError("Frontiere chronologique introuvable")
        bounds.append(dates[pos])
    bounds.append(end)
    if bounds[0] <= dates[0] or len(set(bounds)) != len(bounds):
        raise ValueError("Historique insuffisant pour les plis chronologiques demandes")
    validation_pairs = list(zip(bounds[:4], bounds[1:5]))
    folds = [{"fold": i, "valid_start": start, "valid_stop": stop}
             for i, (start, stop) in enumerate(validation_pairs, 1)]
    test = ({"test_start": bounds[4], "test_stop": bounds[5]}
            if reserve_test else None)
    return folds, test


def _training_rows(data: pd.DataFrame, before: pd.Timestamp) -> pd.DataFrame:
    rows = data.loc[data["eligible_at_j"] & data["true_top5_available"]
                    & data["target_date"].lt(before) & data["relevance"].notna()].copy()
    if rows.empty or rows["date"].nunique() < 20:
        raise ValueError(f"Historique d'entrainement insuffisant avant {before}")
    return rows.sort_values(["date", "ticker"]).reset_index(drop=True)


def _validation_rows(data: pd.DataFrame, start: pd.Timestamp, stop: pd.Timestamp,
                     target_stop: pd.Timestamp | None = None) -> pd.DataFrame:
    rows = data.loc[data["eligible_at_j"] & data["date"].ge(start)
                    & data["date"].lt(stop)].sort_values(["date", "ticker"]).reset_index(drop=True)
    target_stop = stop if target_stop is None else target_stop
    beyond = rows["target_date"].notna() & rows["target_date"].ge(target_stop)
    rows.loc[beyond, ["target_return", "realized_rank", "relevance"]] = np.nan
    rows.loc[beyond, ["target_known", "true_top_available", "true_top5_available",
                      "true_top30", "true_bottom30"]] = False
    rows.loc[beyond, "unknown_results"] = rows.loc[beyond, "eligible_titles"]
    return rows


def _fit_model(method: str, training: pd.DataFrame, params: dict[str, Any]) -> dict[str, Any]:
    x = training[FEATURES]
    imputer = SimpleImputer(strategy="median")
    x_imp = imputer.fit_transform(x)
    if method == "logistique":
        labels = training["realized_rank"].le(5).astype(int)
        if labels.nunique() < 2:
            raise ValueError("Logistique : le bloc doit contenir des titres hors Top 5.")
        scaler = StandardScaler()
        x_fit = scaler.fit_transform(x_imp)
        estimator = LogisticRegression(
            C=params["C"], class_weight=params["class_weight"], max_iter=500,
            solver="liblinear", random_state=42,
        )
        estimator.fit(x_fit, labels)
        return {"method": method, "imputer": imputer, "scaler": scaler,
                "estimator": estimator, "params": params, "features": FEATURES}
    if method == "ranker":
        ordered = training.sort_values(["date", "ticker"]).reset_index(drop=True)
        x_imp = imputer.transform(ordered[FEATURES])
        groups = ordered.groupby("date", sort=False).size().tolist()
        estimator = lgb.LGBMRanker(
            objective="lambdarank", metric="ndcg", label_gain=[0, 1, 2],
            n_estimators=160, learning_rate=0.04, n_jobs=2, random_state=42,
            verbosity=-1, **params,
        )
        estimator.fit(x_imp, ordered["relevance"].astype(int), group=groups,
                      eval_at=[5, 10])
        return {"method": method, "imputer": imputer, "scaler": None,
                "estimator": estimator, "params": params, "features": FEATURES}
    raise ValueError(f"Methode entrainable inconnue: {method}")


def _predict_model(bundle: dict[str, Any], frame: pd.DataFrame) -> np.ndarray:
    x = bundle["imputer"].transform(frame[bundle["features"]])
    if bundle.get("scaler") is not None:
        x = bundle["scaler"].transform(x)
    estimator = bundle["estimator"]
    if bundle["method"] == "logistique":
        return estimator.predict_proba(x)[:, 1]
    return estimator.predict(x)


def _rank_predictions(frame: pd.DataFrame, scores: np.ndarray) -> pd.DataFrame:
    keep = ["date", "ticker", "target_date", "target_return", "target_known",
            "true_top_available", "true_top5_available", "realized_rank", "relevance", "true_top30",
            "true_bottom30", "eligible_titles", "unknown_results"]
    out = frame[keep].copy()
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (len(out),) or not np.isfinite(scores).all():
        raise ValueError("Scores absents, non finis ou de taille incorrecte.")
    out["score"] = scores
    out = out.sort_values(["date", "score", "ticker"], ascending=[True, False, True])
    out["predicted_rank"] = out.groupby("date").cumcount() + 1
    return out.reset_index(drop=True)


def _net_return(gross: float, costs: TradingCosts) -> float:
    return (1.0 + gross) * (1.0 - costs.buy_rate) * (1.0 - costs.sell_rate) - 1.0


def daily_metrics(predictions: pd.DataFrame, costs: TradingCosts,
                  sessions: pd.Series | None = None) -> pd.DataFrame:
    costs.validate()
    rows: list[dict[str, Any]] = []
    for date, group in predictions.groupby("date", sort=True):
        group = group.sort_values("predicted_rank")
        row: dict[str, Any] = {
            "date": date, "universe": len(group),
            "evaluated": bool(group["true_top5_available"].iloc[0]),
            "evaluated10": bool(group["true_top_available"].iloc[0]),
            "unknown_results": int(group["unknown_results"].iloc[0]),
        }
        for k in (5, 10):
            selected = group.head(k)
            if row["evaluated" if k == 5 else "evaluated10"]:
                gross = float(selected["target_return"].mean())
                row.update({
                    f"hits{k}": int(selected["realized_rank"].le(k).sum()),
                    f"top30_share{k}": float(selected["true_top30"].mean()),
                    f"bottom30_share{k}": float(selected["true_bottom30"].mean()),
                    f"zero_winner{k}": int(selected["realized_rank"].le(k).sum() == 0),
                    f"gross_return{k}": gross,
                    f"net_return{k}": _net_return(gross, costs),
                    f"universe_return{k}": float(group["target_return"].mean()),
                    f"universe_net_return{k}": _net_return(float(group["target_return"].mean()), costs),
                })
            else:
                row.update({key: np.nan for key in (
                    f"hits{k}", f"top30_share{k}", f"bottom30_share{k}",
                    f"zero_winner{k}", f"gross_return{k}", f"net_return{k}",
                    f"universe_return{k}", f"universe_net_return{k}")})
        rows.append(row)
    metrics = pd.DataFrame(rows)
    if sessions is not None:
        dates = pd.DatetimeIndex(sessions.unique(), name="date").sort_values()
        metrics = metrics.set_index("date").reindex(dates)
        metrics["evaluated"] = metrics["evaluated"].eq(True)
        metrics["evaluated10"] = metrics["evaluated10"].eq(True)
        for column in ("universe", "unknown_results"):
            metrics[column] = metrics[column].fillna(0).astype(int)
        metrics = metrics.reset_index()
    return metrics


def _inner_choice(method: str, training: pd.DataFrame) -> tuple[dict[str, Any], dict[str, Any]]:
    grid = LOGISTIC_GRID if method == "logistique" else RANKER_GRID
    dates = pd.DatetimeIndex(sorted(training["date"].unique()))
    if len(dates) < 160:
        return dict(grid[0]), {"reason": "historique court", "scores": []}
    inner_start = dates[-126]
    inner_train = training.loc[training["target_date"].lt(inner_start)]
    inner_valid = training.loc[training["date"].ge(inner_start)]
    if inner_train.empty or inner_valid.empty:
        return dict(grid[0]), {"reason": "bloc interne vide", "scores": []}
    scores = []
    zero_cost = TradingCosts()
    for params in grid:
        bundle = _fit_model(method, inner_train, dict(params))
        pred = _rank_predictions(inner_valid, _predict_model(bundle, inner_valid))
        metric = daily_metrics(pred, zero_cost)
        mean_hits10 = metric.loc[metric.evaluated10, "hits10"].mean()
        scores.append({"params": dict(params),
                       "hits5": float(metric.loc[metric.evaluated, "hits5"].mean()),
                       "hits10": None if pd.isna(mean_hits10) else float(mean_hits10)})
    chosen = sorted(scores, key=lambda x: (-x["hits5"], -(x["hits10"] or 0),
                                            _canonical(x["params"])))[0]
    return chosen["params"], {"inner_start": inner_start, "scores": scores}


def _versions() -> dict[str, str]:
    names = ["pandas", "numpy", "pyarrow", "scikit-learn", "lightgbm",
             "joblib", "exchange-calendars", "scipy"]
    return {name: version(name) for name in names}


def _implementation() -> dict[str, Any]:
    return {"python": platform.python_version(), "packages": _versions(),
            "code_sha256": {Path(path).name: sha256_file(Path(path))
                            for path in (__file__, feature_engine.__file__)}}


def _job_complete(folder: Path, expected_fingerprint: str, required_files: set[str]) -> bool:
    done = folder / "DONE.json"
    if not done.is_file():
        return False
    try:
        marker = json.loads(done.read_text(encoding="utf-8"))
        files = marker.get("files")
        if (marker.get("fingerprint") != expected_fingerprint or not isinstance(files, dict)
                or files.keys() != required_files):
            return False
        for name, digest in files.items():
            path = folder / name
            if not path.is_file() or sha256_file(path) != digest:
                return False
        return True
    except (OSError, ValueError, AttributeError):
        return False


def _save_job(folder: Path, fingerprint: str, predictions: pd.DataFrame,
              metrics: pd.DataFrame, metadata: dict[str, Any],
              model: dict[str, Any] | None) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    files = {"predictions.parquet": predictions, "daily_metrics.parquet": metrics}
    for name, frame in files.items():
        _atomic_parquet(folder / name, frame)
    _atomic_json(folder / "metadata.json", metadata)
    if model is not None:
        _atomic_joblib(folder / "fold_model.joblib", model)
    names = [*files, "metadata.json"] + (["fold_model.joblib"] if model is not None else [])
    marker = {"fingerprint": fingerprint,
              "files": {name: sha256_file(folder / name) for name in names},
              "completed_at_utc": pd.Timestamp.now(tz="UTC")}
    _atomic_json(folder / "DONE.json", marker)  # toujours en dernier


def run_validation(data: pd.DataFrame, results_dir: Path, source_sha256: dict[str, str],
                   costs: TradingCosts, reserve_test: bool = True) -> dict[str, Any]:
    """Execute ou reprend les 6 methodes x 4 plis, exclusivement dans Colab."""
    costs.validate()
    folds, test = chronological_folds(data, reserve_test=reserve_test)
    specification = {
        "target": TARGET_VERSION, "features": FEATURES, "source_sha256": source_sha256,
        "folds": folds, "test": test, "costs": asdict(costs),
        "rules": RULES, "logistic_grid": LOGISTIC_GRID, "ranker_grid": RANKER_GRID,
        "training_rule": "target_date < validation_start; expanding history",
        "implementation": _implementation(),
    }
    experiment_fingerprint = _fingerprint(specification)
    root = Path(results_dir)
    experiment_file = root / "experiment.json"
    if experiment_file.exists():
        existing = json.loads(experiment_file.read_text(encoding="utf-8"))
        if existing.get("fingerprint") != experiment_fingerprint:
            raise FileExistsError(
                f"{root} contient une autre experience. Changer EXPERIMENT_ID pour la preserver.")
    else:
        root.mkdir(parents=True, exist_ok=True)
        _atomic_json(experiment_file, {"fingerprint": experiment_fingerprint,
                                      "specification": specification, "versions": _versions()})

    completed, reused = [], []
    for fold in folds:
        start, stop = pd.Timestamp(fold["valid_start"]), pd.Timestamp(fold["valid_stop"])
        validation = _validation_rows(data, start, stop)
        sessions = data.loc[data["date"].ge(start) & data["date"].lt(stop), "date"]
        if validation.empty:
            raise ValueError(f"Pli {fold['fold']}: validation vide")
        for method in FOLD_METHODS:
            job_spec = {"experiment": experiment_fingerprint, "method": method, **fold}
            job_fingerprint = _fingerprint(job_spec)
            folder = root / "folds" / f"fold_{fold['fold']}" / method
            required = JOB_FILES if method in RULES else JOB_FILES | {"fold_model.joblib"}
            if _job_complete(folder, job_fingerprint, required):
                print(f"Reprise: {method}, pli {fold['fold']} deja termine.")
                reused.append(f"{method}/fold_{fold['fold']}")
                continue
            if (folder / "DONE.json").exists():
                raise FileExistsError(
                    f"Checkpoint termine mais incompatible ou corrompu: {folder}. "
                    "Changer EXPERIMENT_ID pour preserver les fichiers existants.")
            model = None
            selection = None
            if method in RULES:
                scores = validation[RULES[method]].to_numpy(dtype=float)
                params = {"score": RULES[method], "direction": "decroissant"}
                n_train = 0
                last_target = None
            else:
                training = _training_rows(data, start)
                if not training["target_date"].lt(start).all():
                    raise AssertionError("Fuite temporelle dans le bloc d'entrainement")
                params, selection = _inner_choice(method, training)
                model = _fit_model(method, training, params)
                scores = _predict_model(model, validation)
                n_train = len(training)
                last_target = training["target_date"].max()
            pred = _rank_predictions(validation, scores)
            metric = daily_metrics(pred, costs, sessions=sessions)
            metadata = {
                "fingerprint": job_fingerprint, "method": method, "fold": fold["fold"],
                "train_rows": n_train, "last_training_target": last_target,
                "valid_start": start, "valid_stop_exclusive": stop,
                "validation_rows": len(validation), "validation_sessions": sessions.nunique(),
                "evaluated_sessions": int(metric["evaluated"].sum()),
                "params": params, "inner_selection": selection,
                "features": FEATURES, "target": TARGET_VERSION, "costs": asdict(costs),
            }
            _save_job(folder, job_fingerprint, pred, metric, metadata, model)
            completed.append(f"{method}/fold_{fold['fold']}")
            print(f"Sauvegarde atomique terminee: {method}, pli {fold['fold']}.", flush=True)
    return {"fingerprint": experiment_fingerprint, "folds": folds, "test": test,
            "completed_now": completed, "reused": reused, "results_dir": str(root)}


def _load_validation_outputs(results_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    daily_frames, metadata_rows = [], []
    root = Path(results_dir)
    experiment = json.loads((root / "experiment.json").read_text(encoding="utf-8"))
    if experiment["fingerprint"] != _fingerprint(experiment["specification"]):
        raise ValueError(f"Manifeste d'experience corrompu : {root / 'experiment.json'}")
    for fold in experiment["specification"]["folds"]:
        for method in FOLD_METHODS:
            folder = root / "folds" / f"fold_{fold['fold']}" / method
            expected = _fingerprint({"experiment": experiment["fingerprint"], "method": method, **fold})
            required = JOB_FILES if method in RULES else JOB_FILES | {"fold_model.joblib"}
            if not _job_complete(folder, expected, required):
                raise ValueError(f"Checkpoint absent ou corrompu : {folder}. Relancer la validation.")
            meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
            daily = pd.read_parquet(folder / "daily_metrics.parquet")
            daily["method"] = method
            daily["fold"] = fold["fold"]
            daily_frames.append(daily)
            metadata_rows.append(meta)
    return pd.concat(daily_frames, ignore_index=True), pd.DataFrame(metadata_rows)


def _moving_block_ci_by_fold(delta: pd.Series, block: int = 10,
                             draws: int = 2_000, seed: int = 42) -> tuple[float, float]:
    """Bootstrap par blocs sans jamais faire traverser une frontiere de pli."""
    rng = np.random.default_rng(seed)
    totals = np.zeros(draws)
    counts = np.zeros(draws, dtype=int)
    for _, values in delta.sort_index().groupby(level="fold", sort=True):
        array = values.to_numpy(dtype=float)
        if not np.isfinite(array).any():
            continue
        if len(array) < block:
            return np.nan, np.nan
        blocks_needed = int(np.ceil(len(array) / block))
        starts = rng.integers(0, len(array) - block + 1, size=(draws, blocks_needed))
        sampled = array[starts[:, :, None] + np.arange(block)].reshape(draws, -1)
        sampled = sampled[:, :len(array)]
        totals += np.nansum(sampled, axis=1)
        counts += np.isfinite(sampled).sum(axis=1)
    if not counts.any():
        return np.nan, np.nan
    combined = totals[counts > 0] / counts[counts > 0]
    return tuple(np.quantile(combined, [0.025, 0.975]))


def validation_verdict(results_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Produit le tableau par pli, les moyennes et les IC face a amplitude."""
    daily, metadata = _load_validation_outputs(results_dir)
    measures = [f"{metric}{k}" for k in (5, 10) for metric in (
        "hits", "top30_share", "bottom30_share", "zero_winner", "gross_return",
        "net_return", "universe_return", "universe_net_return")]

    def summarize(keys):
        groups = daily.groupby(keys)
        summary = groups[measures].mean()
        summary["sessions"] = groups.size()
        summary["sessions_evaluees"] = groups["evaluated"].sum()
        summary["coverage"] = summary["sessions_evaluees"] / summary["sessions"]
        summary["sessions_evaluees10"] = groups["evaluated10"].sum()
        summary["coverage10"] = summary["sessions_evaluees10"] / summary["sessions"]
        for k in (5, 10):
            summary[f"zero_winner_days{k}"] = groups[f"zero_winner{k}"].sum(min_count=1)
        return summary.reset_index()

    by_fold = summarize(["method", "fold"])
    overall = summarize("method")
    compared = [f"{metric}{k}" for k in (5, 10) for metric in
                ("hits", "gross_return", "net_return")]
    paired = daily.pivot(index=["fold", "date"], columns="method", values=compared)
    for measure in ("hits5", "hits10"):
        availability = paired[measure].notna()
        if not availability.eq(availability["amplitude"], axis=0).all().all():
            raise ValueError("Les methodes ne couvrent pas les memes seances.")
    ci_rows = []
    for method in sorted(daily.method.unique()):
        for measure in compared:
            delta = paired[(measure, method)] - paired[(measure, "amplitude")]
            for fold, values in [("Tous", delta), *delta.groupby(level="fold")]:
                lo, hi = _moving_block_ci_by_fold(values)
                ci_rows.append({"method": method, "fold": fold, "metric": measure,
                                "delta": values.mean(), "ci95_low": lo, "ci95_high": hi,
                                "paired_sessions": values.count()})
    intervals = pd.DataFrame(ci_rows)

    ml = overall.loc[overall.method.isin(["logistique", "ranker"])].sort_values(
        ["hits5", "hits10", "net_return5", "method"], ascending=[False, False, False, True])
    if ml["hits5"].isna().any() or len(ml) != 2:
        raise ValueError("Aucune comparaison exploitable des deux modeles entrainables.")
    chosen_method = str(ml.iloc[0]["method"])
    params_for_method = metadata.loc[metadata.method.eq(chosen_method), "params"].tolist()
    canonical_params = [_canonical(p) for p in params_for_method]
    frozen = json.loads(Counter(canonical_params).most_common(1)[0][0])
    decision = {
        "method": chosen_method, "params": frozen, "features": FEATURES,
        "criterion": "hits5 moyen, puis hits10, puis rendement net top5; validation uniquement",
        "historical_reference_only": HISTORICAL_REFERENCE,
        "historical_reference_note": "41,32 % = ancienne cible top 30 % cloture-a-cloture; non comparable.",
    }
    return by_fold, overall, intervals, decision


def train_final_candidate(data: pd.DataFrame, results_dir: Path, model_dir: Path,
                          decision: dict[str, Any], source_sha256: dict[str, str],
                          costs: TradingCosts, cutoff: str | pd.Timestamp | None = None,
                          reserve_test: bool = True) -> dict[str, Any]:
    """Evalue le test une fois, puis reentraine de zero jusqu'a la coupure."""
    folds, test = chronological_folds(data, reserve_test=reserve_test)
    method, params = decision["method"], dict(decision["params"])
    if method not in {"logistique", "ranker"}:
        raise ValueError("Le candidat final doit etre logistique ou ranker")
    if decision["features"] != FEATURES:
        raise ValueError("Les indicateurs du verdict ne correspondent pas au pipeline.")
    latest_target = data.loc[data.target_known, "target_date"].max()
    cutoff_ts = pd.Timestamp(cutoff).normalize() if cutoff is not None else latest_target
    if pd.isna(cutoff_ts) or pd.isna(latest_target) or cutoff_ts > latest_target:
        raise ValueError(f"Coupure non couverte par les cibles connues. Derniere cible : {latest_target}")
    last_validation_target = pd.Series([
        _validation_rows(data, fold["valid_start"], fold["valid_stop"])
        .loc[lambda rows: rows["true_top5_available"], "target_date"].max()
        for fold in folds
    ]).max()
    if cutoff_ts < last_validation_target:
        raise ValueError("La coupure precede des resultats ayant servi a choisir le candidat.")
    experiment = json.loads((Path(results_dir) / "experiment.json").read_text(encoding="utf-8"))
    spec = experiment["specification"]
    implementation = _implementation()
    if (spec["source_sha256"] != source_sha256 or spec["implementation"] != implementation
            or spec["costs"] != asdict(costs) or spec["test"] != _jsonable(test)
            or spec["folds"] != _jsonable(folds)):
        raise ValueError("Le reentrainement exige la meme experience de validation. Relancer la validation.")
    if reserve_test:
        assert test is not None
        test_start, test_stop = pd.Timestamp(test["test_start"]), pd.Timestamp(test["test_stop"])
        observed_stop = min(test_stop, cutoff_ts + pd.Timedelta(days=1))
        test_spec = {"experiment": experiment["fingerprint"],
                     "kind": "retrospective_holdout_once", "method": method, "params": params,
                     "start": test_start, "stop": test_stop, "observed_stop": observed_stop}
        test_fingerprint = _fingerprint(test_spec)
        test_folder = Path(results_dir) / "held_out_test"
        if _job_complete(test_folder, test_fingerprint, JOB_FILES | {"fold_model.joblib"}):
            print("Test retrospectif deja evalue. Resultats OOS reutilises.")
        else:
            if (test_folder / "DONE.json").exists():
                raise FileExistsError(
                    f"{test_folder} contient deja un autre test termine. "
                    "Changer EXPERIMENT_ID afin de ne jamais reevaluer ou ecraser ce test.")
            pretest = _training_rows(data, test_start)
            if not pretest.target_date.lt(test_start).all():
                raise AssertionError("Fuite avant le test")
            test_rows = _validation_rows(data, test_start, observed_stop)
            if not test_rows["true_top5_available"].any():
                raise ValueError("Aucune seance de test evaluable a la date de coupure.")
            pretest_model = _fit_model(method, pretest, params)
            pred = _rank_predictions(test_rows, _predict_model(pretest_model, test_rows))
            test_sessions = data.loc[data.date.ge(test_start) & data.date.lt(observed_stop), "date"]
            metric = daily_metrics(pred, costs, sessions=test_sessions)
            test_meta = {"fingerprint": test_fingerprint, "method": method, "params": params,
                         "train_rows": len(pretest), "last_training_target": pretest.target_date.max(),
                         "test_start": test_start, "test_stop_exclusive": observed_stop,
                         "features": FEATURES, "target": TARGET_VERSION,
                         "selection_used_test": False, "independence_established": False}
            _save_job(test_folder, test_fingerprint, pred, metric, test_meta, pretest_model)
            print("Test retrospectif sauvegarde avant reentrainement final.")

    usable = data.eligible_at_j & data.true_top5_available & data.relevance.notna()
    final_rows = data.loc[usable & data.target_date.le(cutoff_ts)].copy()
    final_rows = final_rows.sort_values(["date", "ticker"]).reset_index(drop=True)
    if final_rows.empty:
        raise ValueError("Aucune cible complete connue a la date de coupure")
    final_spec = {"kind": "production_candidate", "method": method, "params": params,
                  "cutoff": cutoff_ts, "source_sha256": source_sha256,
                  "features": FEATURES, "target": TARGET_VERSION,
                  "experiment": experiment["fingerprint"], "implementation": implementation}
    final_fingerprint = _fingerprint(final_spec)
    out = Path(model_dir)
    done = out / "DONE.json"
    if done.exists():
        if _job_complete(out, final_fingerprint, MODEL_FILES):
            print("Candidat final identique deja present: aucun reentrainement.")
            return json.loads((out / "metadata.json").read_text(encoding="utf-8"))
        raise FileExistsError(f"{out} contient un autre candidat. Changer CANDIDATE_DIR pour le preserver.")

    started = out / "STARTED.json"
    if out.exists() and any(out.iterdir()):
        if not started.is_file():
            raise FileExistsError(
                f"{out} contient des fichiers sans manifeste STARTED.json; "
                "choisir un nouveau CANDIDATE_DIR pour les preserver.")
        previous = json.loads(started.read_text(encoding="utf-8"))
        if previous.get("fingerprint") != final_fingerprint:
            raise FileExistsError(
                f"{out} contient un autre reentrainement incomplet; changer CANDIDATE_DIR.")
    else:
        out.mkdir(parents=True, exist_ok=True)
        _atomic_json(started, {"fingerprint": final_fingerprint,
                               "specification": final_spec,
                               "started_at_utc": pd.Timestamp.now(tz="UTC")})

    print(f"Reentrainement final depuis zero: {method}, {len(final_rows):,} lignes, "
          f"coupure {cutoff_ts.date()}.", flush=True)
    bundle = _fit_model(method, final_rows, params)
    _atomic_joblib(out / "model.joblib", bundle)
    _atomic_joblib(out / "preprocessing.joblib",
                   {"imputer": bundle["imputer"], "scaler": bundle.get("scaler"),
                    "features": FEATURES})
    _atomic_joblib(out / "estimator.joblib", bundle["estimator"])
    metadata = {
        "fingerprint": final_fingerprint, "status": "candidate_separe_du_modele_quotidien_actuel",
        "method": method, "params": params, "features": FEATURES, "target": TARGET_VERSION,
        "price_basis": PRICE_BASIS, "cutoff_date": cutoff_ts,
        "training_signal_start": final_rows.date.min(), "training_signal_end": final_rows.date.max(),
        "last_known_target": final_rows.target_date.max(), "training_rows": len(final_rows),
        "training_sessions": final_rows.date.nunique(), "source_sha256": source_sha256,
        "training_audit": {
            "rows_examined": len(data),
            "sessions_examined": data.date.nunique(),
            "rows_excluded": len(data) - len(final_rows),
            "sessions_excluded": data.date.nunique() - final_rows.date.nunique(),
            "rows_excluded_at_j": int((~data.eligible_at_j).sum()),
            "rows_without_true_top5": int((data.eligible_at_j & ~usable).sum()),
            "rows_known_after_cutoff": int((usable & data.target_date.gt(cutoff_ts)).sum()),
        },
        "validation_results": str(Path(results_dir)), "decision": decision,
        "retrained_from_scratch": True, "held_out_test_evaluated": reserve_test,
        "versions": implementation["packages"], "implementation": implementation,
        "prices_history_start": data.attrs["prices_history_start"],
        "market_history_start": data.attrs["market_history_start"],
    }
    _atomic_json(out / "metadata.json", metadata)
    _atomic_json(done, {"fingerprint": final_fingerprint,
                        "files": {name: sha256_file(out / name) for name in sorted(MODEL_FILES)},
                        "completed_at_utc": pd.Timestamp.now(tz="UTC")})
    return metadata


def _latest_completed_session(now_utc: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    now_utc = pd.Timestamp(now_utc)
    if now_utc.tzinfo is None:
        now_utc = now_utc.tz_localize("UTC")
    else:
        now_utc = now_utc.tz_convert("UTC")
    today = now_utc.tz_convert("America/New_York").tz_localize(None).normalize()
    cal = xc.get_calendar("XNYS", start=today - pd.Timedelta(days=14),
                          end=today + pd.Timedelta(days=14))
    sessions = pd.DatetimeIndex(cal.sessions)
    candidates = sessions[sessions.tz_localize(None) <= today]
    last = candidates[-1]
    if now_utc < cal.session_close(last):
        last = cal.previous_session(last)
    target = cal.next_session(last)
    return last.tz_localize(None), cal.session_close(last), cal.session_open(target)


def _load_candidate_metadata(model_dir: Path) -> dict[str, Any]:
    path = model_dir / "metadata.json"
    if not path.is_file():
        raise FileNotFoundError(f"Candidat absent : {path}. Executer le parcours A.")
    metadata = json.loads(path.read_text(encoding="utf-8"))
    if not _job_complete(model_dir, metadata["fingerprint"], MODEL_FILES):
        raise ValueError(f"Candidat incomplet ou corrompu : {model_dir}")
    if metadata["target"] != TARGET_VERSION or metadata["features"] != FEATURES:
        raise ValueError(f"Schema ou cible du candidat incompatible : {model_dir}")
    if metadata["implementation"]["code_sha256"] != _implementation()["code_sha256"]:
        raise ValueError("Utiliser la version du code qui a produit le candidat.")
    versions = _versions()
    for package in ("scikit-learn", "lightgbm"):
        if versions[package] != metadata["versions"][package]:
            raise ValueError(f"Candidat : installer {package}=={metadata['versions'][package]}.")
    return metadata


def _daily_feature_batch(prices: pd.DataFrame, market: pd.DataFrame,
                         day: pd.Timestamp) -> pd.DataFrame:
    batch, _, _, _ = _prepare_features(prices.loc[prices.date.le(day)],
                                       market.loc[market.date.le(day)])
    return batch.loc[batch.date.eq(day)].reset_index(drop=True)


def prepare_daily_batch(model_dir: Path, prices_path: Path, market_path: Path) -> pd.DataFrame:
    """Prépare J à partir de Parquet nettoyés mis à jour sur la même base."""
    metadata = _load_candidate_metadata(Path(model_dir))
    for path in (prices_path, market_path):
        if not Path(path).is_file():
            raise FileNotFoundError(f"Parquet quotidien absent : {path}")
    prices = _normalise_keys(pd.read_parquet(prices_path), "prices quotidien")
    market = pd.read_parquet(market_path)
    _validate_schema(None, prices, market)
    market["date"] = pd.to_datetime(market["date"], errors="raise").dt.normalize()
    day, _, _ = _latest_completed_session(pd.Timestamp.now(tz="UTC"))
    if day not in set(prices["date"]) or day not in set(market["date"]):
        raise ValueError(f"Parquet quotidiens perimes. Seance attendue : {day.date()}.")
    for name, frame, start_key in (("prices", prices, "prices_history_start"),
                                    ("market", market, "market_history_start")):
        start = pd.Timestamp(metadata[start_key])
        if frame["date"].min() > start:
            raise ValueError(f"{name} quotidien : conserver l'historique depuis {start.date()}.")
    prices = prices.loc[prices.date.ge(pd.Timestamp(metadata["prices_history_start"]))]
    market = market.loc[market.date.ge(pd.Timestamp(metadata["market_history_start"]))]
    return _daily_feature_batch(prices, market, day)


def load_daily_archive(archive_dir: Path, signal_date, top_k: int = 10) -> pd.DataFrame:
    """Relit une archive validée, même sans données et sans modèle."""
    if top_k not in {5, 10}:
        raise ValueError("top_k doit valoir 5 ou 10")
    day = pd.Timestamp(signal_date).normalize()
    folder = Path(archive_dir) / f"{day:%Y-%m-%d}"
    if not (folder / "DONE.json").is_file():
        raise FileNotFoundError(f"Aucune archive terminee : {folder}")
    marker = json.loads((folder / "DONE.json").read_text(encoding="utf-8"))
    ranked_path = folder / "ranking.parquet"
    if (not ranked_path.is_file() or marker.get("ranking_sha256") != sha256_file(ranked_path)
            or pd.Timestamp(marker["signal_date"]) != day
            or pd.Timestamp(marker["issued_at_utc"]) >= pd.Timestamp(marker["target_open_utc"])):
        raise ValueError(f"Archive quotidienne invalide : {folder}")
    ranked = pd.read_parquet(ranked_path)
    ranked["issued_at_utc"] = marker["issued_at_utc"]
    return ranked.head(top_k)


def _utc_now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


def classify_next_session(model_dir: Path, batch: pd.DataFrame, archive_dir: Path,
                          top_k: int = 10) -> tuple[pd.DataFrame, str]:
    """Classe sans entrainer; relit une archive ou refuse une creation retroactive."""
    if top_k not in {5, 10}:
        raise ValueError("top_k doit valoir 5 ou 10")
    model_dir = Path(model_dir)
    day = _normalise_keys(batch, "lot quotidien")
    if day.date.nunique() != 1 or len(day) < top_k:
        raise ValueError(f"Le lot quotidien doit contenir une seule seance et au moins {top_k} titres")
    signal_date = pd.Timestamp(day.date.iloc[0]).normalize()
    folder = Path(archive_dir) / f"{signal_date:%Y-%m-%d}"
    done = folder / "DONE.json"
    if done.is_file():
        return load_daily_archive(archive_dir, signal_date, top_k), "Archive existante relue."
    now = _utc_now()
    latest, close_time, target_open = _latest_completed_session(now)
    if signal_date != latest:
        raise ValueError(
            f"Creation retroactive refusee: lot du {signal_date.date()}, derniere cloture "
            f"admissible {latest.date()}. Une archive existante reste relisible.")
    if not (close_time <= now < target_open):
        raise ValueError("Le signal doit etre horodate apres la cloture de J et avant l'ouverture de J+1.")
    metadata = _load_candidate_metadata(model_dir)
    if signal_date < pd.Timestamp(metadata["cutoff_date"]):
        raise ValueError("Le candidat utilise des cibles posterieures a la seance du signal.")
    missing = sorted(set(FEATURES) - set(day.columns))
    if missing:
        raise ValueError(f"Lot quotidien : colonnes manquantes {missing}")
    if not np.isfinite(day[FEATURES].to_numpy(dtype=float, na_value=np.nan)).all():
        raise ValueError("Lot quotidien : indicateurs manquants ou infinis")
    bundle = joblib.load(model_dir / "model.joblib")
    scores = _predict_model(bundle, day)
    if scores.shape != (len(day),) or not np.isfinite(scores).all():
        raise ValueError("Scores quotidiens invalides.")
    ranked = day[["date", "ticker"]].copy()
    ranked["score"] = scores
    ranked = ranked.sort_values(["score", "ticker"], ascending=[False, True]).reset_index(drop=True)
    ranked["rank"] = np.arange(1, len(ranked) + 1)
    ranked["target_date"] = target_open.tz_convert("America/New_York").date()
    ranked["model_sha256"] = sha256_file(model_dir / "model.joblib")
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as staging:
        stage = Path(staging) / "archive"
        _atomic_parquet(stage / "ranking.parquet", ranked)
        digest = sha256_file(stage / "ranking.parquet")
        issued_at = _utc_now()
        if issued_at >= target_open:
            raise ValueError("L'ouverture de J+1 est passee pendant le calcul.")
        _atomic_json(stage / "DONE.json", {"signal_date": signal_date, "target_open_utc": target_open,
                     "issued_at_utc": issued_at, "model_sha256": ranked.model_sha256.iloc[0],
                     "ranking_sha256": digest})
        if _utc_now() >= target_open:
            raise ValueError("L'ouverture de J+1 est passee pendant l'ecriture.")
        try:
            stage.rename(folder)
        except OSError:
            if done.is_file():
                return load_daily_archive(archive_dir, signal_date, top_k), "Archive existante relue."
            raise
        if _utc_now() >= target_open:
            folder.rename(stage)
            raise ValueError("Publication hors delai refusee.")
    ranked["issued_at_utc"] = str(issued_at)
    return ranked.head(top_k), "Nouveau signal prospectif archive avant l'ouverture."

