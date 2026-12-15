"""Keep dates, countdown, price history and signal details on one published batch."""
def adapt(body):
    def replace(old, new):
        nonlocal body
        if body.count(old) != 1:
            raise ValueError(f"Dashboard structure changed at {old!r}")
        body = body.replace(old, new)

    # A live countdown only makes sense on the live forecast, not on a replay.
    replace("    show_cycle_countdown.__wrapped__()\n", "")
    replace("    show_cycle_countdown()\n", "")
    replace('@st.fragment(run_every=60)\ndef watch_daily_archive',
            '@st.fragment(run_every=2)\ndef watch_daily_archive')
    replace('    show_metrics(out, snapshot, day, context["quote_date"])',
            '''    if not historical:
        batch = None if out.empty else (out.target_date.iloc[0], day, len(out))
        show_cycle_countdown(batch)
    show_metrics(out, snapshot, day, context["quote_date"])''')
    replace('    with st.container(key="home_status"):\n        st.caption(status)',
            '''    if historical or out.empty or snapshot.close.isna().any():
        with st.container(key="home_status"):
            st.caption(status)''')

    # The default profile snapshot predates later daily publications.
    replace('            snapshot, closes = load_market_snapshot(PRICES_PATH, PRICES_PATH.stat().st_mtime_ns, pd.Timestamp(day))',
            '''            prices = PRICES_PATH
            if source == "Archives quotidiennes":
                folder = paths[source].parent / f"snapshot_{pd.Timestamp(day):%Y-%m-%d}"
                if (folder / "prices.parquet").is_file():
                    prices = folder / "prices.parquet"
                indicators = folder / "risk_dataset.parquet"
                if indicators.is_file():
                    data = load_data(indicators, indicators.stat().st_mtime_ns)
            snapshot, closes = load_market_snapshot(prices, prices.stat().st_mtime_ns, pd.Timestamp(day))''')
    return body
