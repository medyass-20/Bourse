"""Historical replays only: reuse frozen models and write to a separate signal archive."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from .config import FEATURES, MARKET_PATH, MODELS_DIR, PRICES_PATH, PROJECT_DIR, REPORTS_DIR
from .data_loader import load_sources
from .features import build_features
from .inference import load_bundle
from . import inference
from .presentation import read_archive
from .session_calendar import CalendarCoverageError, _nyse_schedule, session_date, session_pair
from .signals import associate_results, issue_signals

DEFAULT_ARCHIVE = REPORTS_DIR / "historical_replays" / "signals.sqlite3"


def year_archive(year=2026):
    return DEFAULT_ARCHIVE.parent / str(year) / "signals.sqlite3"


def target_sessions(start, end):
    """NYSE sessions within an inclusive calendar range, including holidays/early closes."""
    start, end = session_date(start), session_date(end)
    if end < start:
        raise ValueError("La fin de plage précède le début.")
    schedules = pd.concat([_nyse_schedule(year) for year in range(start.year, end.year + 1)])
    dates = pd.DatetimeIndex(schedules.date).unique().sort_values()
    return list(dates[(dates >= start) & (dates <= end)])


def signal_session(target):
    """Find the actual preceding NYSE session, never subtract a civil/business day."""
    target = session_date(target)
    schedule = _nyse_schedule(target.year).sort_values("date").reset_index(drop=True)
    positions = schedule.index[schedule.date.eq(target)]
    if not len(positions):
        raise CalendarCoverageError(f"{target.date()} n'est pas une séance NYSE couverte.")
    if positions[0] == 0:
        raise CalendarCoverageError(f"Séance précédente non couverte pour {target.date()}.")
    day = schedule.iloc[positions[0] - 1].date
    return day, session_pair(day, schedule)


def default_models_dir():
    preparation = PROJECT_DIR / "experiments/step5_preparation"
    manifest = preparation / "manifest.json"
    if manifest.is_file():
        return preparation / json.loads(manifest.read_text(encoding="utf-8"))["run_directory"] / "models"
    return MODELS_DIR


def load_candidates(directory):
    candidates = []
    for stem in ["latest", "evaluation"]:
        path = Path(directory) / f"{stem}.joblib"
        if path.is_file() and path.with_suffix(".json").is_file():
            bundle, metadata = load_bundle(path)
            # Both feature and target training dates must be safe; do not trust only one.
            cutoffs = [session_date(metadata[key]) for key in ["training_end", "last_target_date"] if key in metadata]
            if not cutoffs:
                raise ValueError(f"Fin d'entraînement absente : {path}.")
            candidates.append({"artifact": stem, "bundle": bundle, "metadata": metadata, "cutoff": max(cutoffs)})
    if not candidates:
        raise ValueError(f"Aucun modèle latest/evaluation avec métadonnées dans {directory}.")
    return candidates


def choose_candidate(candidates, day, target):
    for candidate in candidates:
        if candidate["cutoff"] <= day and candidate["cutoff"] < target:
            return candidate
    limits = ", ".join(f"{c['artifact']} : {c['cutoff'].date()}" for c in candidates)
    raise ValueError(f"Aucun modèle admissible : les entraînements ({limits}) dépassent J={day.date()} "
                     f"ou incluent la cible {target.date()}.")


def prepare_sources(prices, market, targets, additional_sources=()):
    """Compute causal rolling indicators once per independent source, never merge adjustments.

    Each row still depends only on its prefix ending at J. Tests compare these cached
    rows and scores with separate calls truncated at each J, including future perturbations.
    """
    days = []
    for target in targets:
        try:
            days.append(signal_session(target)[0])
        except ValueError:
            pass
    if not days:
        return []
    sources = [{"name": "Sources principales", "prices": prices, "market": market}, *additional_sources]
    prepared = []
    for source in sources:
        p = source["prices"].loc[source["prices"].date.le(max(days))]
        m = source["market"].loc[source["market"].date.le(max(days))]
        if p.empty or m.empty:
            continue
        features = build_features(p, m).dropna(subset=FEATURES)
        features = features.loc[features.date.isin(days)]
        expected = set(target_sessions(m.date.min(), m.date.max()))
        gaps = sorted(expected.difference(m.date))
        prepared.append({**source, "features": {day: rows for day, rows in features.groupby("date")},
                         "market_days": set(m.date), "price_days": set(p.date),
                         "first_market_gap": gaps[0] if gaps else None})
    return prepared


def plan_target(target, candidates, sources, tickers=None):
    report = {"target_date": str(target.date()), "status": "unavailable"}
    try:
        day, pair = signal_session(target)
        report["signal_date"] = str(day.date())
        candidate = choose_candidate(candidates, day, target)
        report.update(model_artifact=candidate["artifact"], model_sha256=candidate["metadata"]["model_sha256"],
                      last_training_date=str(candidate["cutoff"].date()))
        if inference._utc_now() < pair["signal_close_at_utc"]:
            raise ValueError(f"La séance J={day.date()} n'est pas encore clôturée.")
        options, reasons = [], []
        for index, source in enumerate(sources):
            if day not in source["market_days"] or day not in source["price_days"]:
                reasons.append(f"{source['name']} : cours ou données de marché absents à J={day.date()}")
                continue
            if source["first_market_gap"] is not None and source["first_market_gap"] <= day:
                reasons.append(f"{source['name']} : séances NYSE manquantes dans les données de marché")
                continue
            rows = source["features"].get(day, pd.DataFrame())
            if tickers:
                if rows.empty or set(tickers).difference(rows.ticker):
                    reasons.append(f"{source['name']} : historique complet indisponible pour les actions demandées")
                    continue
                rows = rows[rows.ticker.isin(tickers)]
            if rows.empty:
                reasons.append(f"{source['name']} : historique insuffisant pour les 22 indicateurs à J={day.date()}")
                continue
            quotes = source["prices"].loc[source["prices"].date.eq(target)]
            observed = int(quotes.ticker.isin(rows.ticker).sum())
            options.append(((observed, len(rows), -index), index, rows))
        if not options:
            raise ValueError(" ; ".join(reasons) or f"Aucune donnée disponible jusqu'à J={day.date()}.")
        _, index, rows = max(options, key=lambda value: value[0])
        report.update(status="eligible", source=sources[index]["name"], admissible_actions=len(rows),
                      excluded_actions=sorted(set(sources[index]["prices"].ticker).difference(rows.ticker)))
        return report, candidate, index, rows
    except (ValueError, OSError) as exc:
        report["reason"] = str(exc)
        return report, None, None, None


def replay_targets(prices, market, targets, candidates, archive_path=DEFAULT_ARCHIVE, tickers=None,
                   *, additional_sources=(), assess_only=False):
    """Replay causal J inputs, then associate outcomes once per source for a large batch."""
    archive_path = Path(archive_path).resolve()
    if (archive_path.is_relative_to(PROJECT_DIR.resolve())
            and not archive_path.is_relative_to(DEFAULT_ARCHIVE.parent.resolve())):
        raise ValueError("Les nouveaux rejeux doivent rester dans reports/historical_replays ; archives existantes protégées.")
    targets = sorted({session_date(value) for value in targets})
    sources = prepare_sources(prices, market, targets, additional_sources)
    reports, issued_groups = [], {}
    for target in targets:
        report, candidate, index, rows = plan_target(target, candidates, sources, tickers)
        reports.append(report)
        if report["status"] != "eligible" or assess_only:
            continue
        try:
            issued = issue_signals(rows, candidate["bundle"], candidate["metadata"], archive_path=archive_path,
                                   signal_date=pd.Timestamp(report["signal_date"]), signal_kind="historical_replay")
            issued_groups.setdefault(index, []).extend(issued.signal_id.tolist())
            report.update(status="archived", signals=len(issued),
                          amplitude_threshold_q=float(issued.amplitude_threshold_q.iloc[0]))
        except (ValueError, OSError) as exc:
            report["status"] = "error"
            report["reason"] = str(exc)
    results = []
    for index, ids in issued_groups.items():
        results.append(associate_results(sources[index]["prices"], archive_path, signal_ids=ids))
    if results:
        outcomes = pd.concat(results, ignore_index=True)
        counts = outcomes.groupby([outcomes.target_date.dt.strftime("%Y-%m-%d"), "model_sha256"])
        for report in reports:
            if report["status"] == "archived":
                group = counts.get_group((report["target_date"], report["model_sha256"]))
                report.update(observed=int(group.result_status.eq("observed").sum()),
                              pending=int(group.result_status.eq("pending").sum()))
    return reports


def main(argv=None):
    parser = argparse.ArgumentParser(description="Préparer des rejeux historiques J+1 dans une archive dédiée, sans entraînement.")
    parser.add_argument("--targets", nargs="+", help="Séances cibles individuelles YYYY-MM-DD.")
    parser.add_argument("--start", help="Début inclusif d'une plage de dates cibles.")
    parser.add_argument("--end", help="Fin inclusive de la plage.")
    parser.add_argument("--year", type=int, help="Année entière ; archive séparée et dates indisponibles consignées.")
    parser.add_argument("--include-recent", action="store_true", help="Réutiliser aussi les snapshots prospectifs locaux, sans les fusionner.")
    parser.add_argument("--assess-only", action="store_true", help="Vérifier la couverture sans émettre de signal.")
    parser.add_argument("--prices", type=Path, default=PRICES_PATH)
    parser.add_argument("--market", type=Path, default=MARKET_PATH)
    parser.add_argument("--models-dir", type=Path, default=default_models_dir())
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--tickers", nargs="+")
    args = parser.parse_args(argv)
    if sum([bool(args.targets), bool(args.start or args.end), args.year is not None]) != 1 or bool(args.start) != bool(args.end):
        parser.error("Choisir --targets, --year, ou bien --start ET --end.")
    args.archive = args.archive or (year_archive(args.year) if args.year is not None else DEFAULT_ARCHIVE)
    try:
        targets = ([session_date(value) for value in args.targets] if args.targets else
                   target_sessions(f"{args.year}-01-01", f"{args.year}-12-31") if args.year is not None else
                   target_sessions(args.start, args.end))
        if not targets:
            raise ValueError("La plage ne contient aucune séance NYSE.")
        prices, market = load_sources(args.prices, args.market)
        candidates = load_candidates(args.models_dir)
        additional, provenance = [], []
        source_paths = [(args.prices, args.market)]
        if args.include_recent:
            for folder in sorted((REPORTS_DIR / "step6_final/prospective").glob("snapshot_*")):
                if (folder / "prices.parquet").is_file() and (folder / "market.parquet").is_file():
                    p, m = load_sources(folder / "prices.parquet", folder / "market.parquet")
                    additional.append({"name": folder.name, "prices": p, "market": m})
                    source_paths.append((folder / "prices.parquet", folder / "market.parquet"))
        for pp, mp in source_paths:
            provenance.append({str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest() for path in [pp, mp]})
        reports = replay_targets(prices, market, targets, candidates, args.archive, args.tickers,
                                 additional_sources=additional, assess_only=args.assess_only)
        eligible = [r for r in reports if r["status"] in ["eligible", "archived"]]
        report = {"signal_kind": "historical_replay", "checked_at_utc": inference._utc_now().isoformat(),
                  "archive": str(args.archive.resolve()),
                  "prices": str(args.prices.resolve()), "market": str(args.market.resolve()), "source_sha256": provenance,
                  "summary": {"requested_sessions": len(reports), "eligible_sessions": len(eligible),
                              "first_eligible_target": eligible[0]["target_date"] if eligible else None,
                              "last_eligible_target": eligible[-1]["target_date"] if eligible else None,
                              "signals": sum(r.get("signals", 0) for r in reports),
                              "observed": sum(r.get("observed", 0) for r in reports),
                              "pending": sum(r.get("pending", 0) for r in reports)},
                  "sessions": reports,
                  "notice": "Reconstruction rétrospective sur cours ajustés actuels ; ne compte pas comme suivi prospectif."}
        # Only artifacts within the dedicated destination are written.
        args.archive.parent.mkdir(parents=True, exist_ok=True)
        args.archive.with_suffix(".report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        pd.DataFrame(reports).to_csv(args.archive.with_suffix(".coverage.csv"), index=False)
        if args.archive.is_file():
            read_archive(args.archive).to_csv(args.archive.with_suffix(".csv"), index=False)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        if args.assess_only:
            return 0
        return 0 if (eligible and not any(r["status"] == "error" for r in reports)
                     and (args.year is not None or all(r["status"] == "archived" for r in reports))) else 2
    except (ValueError, OSError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
