"""Canonical target-session selection and cached inputs for the comparison view."""
from pathlib import Path

import pandas as pd
import streamlit as st

from risk_ai.comparison import source_date_coverage
from risk_ai.presentation import read_archive

def signature(path):
    stamps = []
    for file in (path, path.with_name(path.name + "-wal")):
        try:
            info = file.stat()
            stamps.append((info.st_mtime_ns, info.st_size))
        except FileNotFoundError:
            stamps.append(None)
    return tuple(stamps)

@st.cache_data(show_spinner=False, max_entries=24)
def comparison_archive(path, stamps):
    return read_archive(path)

@st.cache_data(show_spinner=False, max_entries=8)
def comparison_coverage(paths, stamps):
    return source_date_coverage([Path(path) for path in paths])

def choose_target_sessions(options):
    keys = [day.strftime("%d/%m/%Y") for day in options]
    durable_key = "comparison_selected_target_dates"
    widget_key = "comparison_target_dates_iso"

    def save_selection():
        st.session_state[durable_key] = tuple(st.session_state[widget_key])

    if keys and durable_key not in st.session_state:
        st.session_state[durable_key] = tuple(keys[:1])
    remembered = tuple(key for key in st.session_state.get(durable_key, ()) if key in keys)
    chosen = st.multiselect(
        "Séances cibles (J+1)", keys,
        default=[key for key in remembered if key in keys],
        placeholder="Sélectionner des séances cibles",
        key=widget_key, on_change=save_selection,
    )
    # An archive refresh may rebuild the widget when the available dates change.
    # Keep the committed selection separately from the widget's lifecycle.
    effective = chosen or remembered
    return [pd.to_datetime(key, format="%d/%m/%Y") for key in effective]

def publication_counts(selected, shown, tickers):
    from src.ingestion import load_tickers
    from risk_ai.config import BOURSE_ROOT

    daily = selected[selected.signal_kind.eq("prospective")]
    symbols = set(tickers or load_tickers(BOURSE_ROOT / "tickers.txt"))
    missing = {}
    for date, group in daily.groupby("target_date"):
        absent = symbols - set(group.ticker)
        if absent:
            missing[date] = sorted(absent)
    published, unavailable = st.columns(2)
    published.metric("Prévisions publiées", int(shown.signal_kind.eq("prospective").sum()))
    unavailable.metric("Sans prévision", sum(map(len, missing.values())))
    if missing:
        with st.expander("Titres sans prévision"):
            for date, names in missing.items():
                st.write(f"{date:%d/%m/%Y} · Aucune prévision publiée pour cette séance · {', '.join(names)}")


def rewrite(body):
    def replace(old, new):
        nonlocal body
        if body.count(old) != 1:
            raise ValueError("Ancre unique introuvable pour le filtre de comparaison : " + old[:100])
        body = body.replace(old, new, 1)

    replace('def show_comparisons(daily_archive):',
            'from comparison_overlay import comparison_archive, comparison_coverage, choose_target_sessions, signature, publication_counts\n\n\n@st.fragment\ndef show_comparisons(daily_archive):')
    replace('            archived = read_archive(paths[name])',
            '            archived = comparison_archive(paths[name], signature(paths[name]))')
    replace('                        "comparison_month", "comparison_target_year", "comparison_tickers",',
            '                        "comparison_month", "comparison_target_year", "comparison_tickers",\n                        "comparison_selected_target_dates", "comparison_target_dates_iso",')
    replace('    st.caption(f"{rows.target_date.nunique()} séances cibles archivées à partir du 01/01/2026")\n'
            '    coverage = source_date_coverage([SOURCE_PRICES_PATH, SOURCE_MARKET_PATH, PRICES_PATH,\n'
            '        *sorted((LEGACY_REPORTS_DIR / "step6_final/prospective").glob("snapshot_*/prices.parquet"))])',
            '    coverage_paths = [SOURCE_PRICES_PATH, SOURCE_MARKET_PATH, PRICES_PATH,\n'
            '        *sorted((LEGACY_REPORTS_DIR / "step6_final/prospective").glob("snapshot_*/prices.parquet"))]\n'
            '    coverage = comparison_coverage(coverage_paths, tuple(signature(path) for path in coverage_paths))')
    replace('            target_dates = st.multiselect("Séances cibles (J+1)", options,\n'
            '                format_func=lambda value: pd.Timestamp(value).strftime("%d/%m/%Y"),\n'
            '                placeholder="Toutes les séances archivées", key="comparison_dates")\n'
            '            selected_dates = target_dates or sorted(rows.target_date.unique())',
            '            target_dates = choose_target_sessions(options)\n'
            '            selected_dates = options if target_dates is None else target_dates')
    replace('    shown = filter_comparisons(rows, target_dates, tickers, selected_kinds, models)\n'
            '    if date_mode == "Plage de dates" and not target_dates:\n'
            '        shown = shown.iloc[:0]',
            '    selected_rows = rows if target_dates is None else rows.loc[rows["target_date"].isin(target_dates)]\n'
            '    shown = filter_comparisons(selected_rows, tickers=tickers, kinds=selected_kinds, models=models)')
    replace('    with st.expander("Calendrier et couverture des données"):\n',
            '    with st.expander("Calendrier et couverture des données"):\n'
            '        st.caption(f"Archive complète · {rows.target_date.nunique()} séances cibles depuis le 01/01/2026")\n')
    replace("@st.fragment\ndef show_comparisons(daily_archive):",
            "def show_comparisons(daily_archive):")
    route = body.index("\n\nmode = navigation()")
    remaining = body.index('\nif mode == "Prochaine séance":', route)
    other_views = body[remaining:].lstrip("\n")
    comparison = """
mode = navigation()
if mode == "Prévisions vs résultats observés":
    show_cycle_countdown.__wrapped__()
    daily_archive = comparison_daily_archive()
    watch_daily_archive(daily_archive)
    show_comparisons(daily_archive)
else:
    show_cycle_countdown()
"""
    body = body[:route] + "\n\n" + comparison.lstrip("\n") + "".join(
        "    " + line if line.strip() else line for line in other_views.splitlines(keepends=True))
    replace('    with st.expander("Traçabilité des signaux comparés"):\n'
            '        show_next_systemd_run(scheduled_cycle)',
            '    with st.expander("Traçabilité des signaux comparés"):\n'
            '        show_next_systemd_run.__wrapped__(scheduled_cycle)')
    replace('        col.metric(label, summary[field])',
            '        col.metric(label, summary[field])\n'
            '    publication_counts(filter_comparisons(selected_rows, kinds=selected_kinds, models=models), shown, tickers)')
    result_start = body.index("    summary = comparison_summary(shown)")
    nl = chr(10)
    result_end = body.index(nl * 2 + "@st.fragment(run_every=60)", result_start)
    render = body[result_start:result_end]
    wrapper = ('    selection_key = tuple(sorted(str(day) for day in (target_dates or ())))' + nl
               + '    with st.container(key=f"comparison_results_{hash(selection_key)}"):' + nl)
    body = body[:result_start] + wrapper + "".join(
        "    " + line if line.strip() else line for line in render.splitlines(keepends=True)) + body[result_end:]
    return body
