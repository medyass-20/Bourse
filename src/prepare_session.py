"""Prépare data/processed/seance.parquet pour le notebook, sans entraînement."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote
from urllib.request import Request, urlopen

import exchange_calendars as xc
import numpy as np
import pandas as pd

from src.features import compute_features, feature_columns
from src.ingestion import CLOSE_HOUR_NY, load_tickers


def history(ticker, sessions):
    start = int(sessions[0].tz_localize('UTC').timestamp())
    end = int((sessions[-1]+pd.Timedelta(days=1)).tz_localize('UTC').timestamp())
    url = (f'https://query1.finance.yahoo.com/v8/finance/chart/{quote(ticker)}'
           f'?period1={start}&period2={end}&interval=1d')
    with urlopen(Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=30) as response:
        result = json.load(response)['chart']['result'][0]
    dates = pd.to_datetime(result['timestamp'],unit='s',utc=True).tz_convert(
        'America/New_York').tz_localize(None).normalize()
    bars = pd.DataFrame(result['indicators']['quote'][0],index=dates).reindex(sessions)
    adjusted = pd.Series(result['indicators']['adjclose'][0]['adjclose'],index=dates)
    factor = adjusted.reindex(sessions)/bars.close
    ohlc = ['open','high','low','close']
    bars[ohlc] = bars[ohlc].mul(factor,axis=0)
    if not np.isfinite(bars[ohlc]).all().all() or (bars[ohlc]<=0).any().any():
        raise ValueError(f'{ticker} : historique incomplet ou prix invalides')
    if not ticker.startswith('^') and (bars.volume.isna() | (bars.volume<=0)).any():
        raise ValueError(f'{ticker} : volume absent ou nul')
    return bars.rename_axis('date').reset_index().assign(ticker=ticker)


def prepare(feature_set='core'):
    root = Path(__file__).resolve().parents[1]
    now = pd.Timestamp.now(tz='America/New_York')
    today = now.tz_localize(None).normalize()
    cutoff = today if now.hour>=CLOSE_HOUR_NY else today-pd.Timedelta(days=1)
    cal = xc.get_calendar('XNYS',start=today-pd.Timedelta(days=160),end=today+pd.Timedelta(days=15))
    sessions = cal.sessions_in_range(today-pd.Timedelta(days=150),cutoff).tz_localize(None)[-70:]
    tickers = load_tickers(root/'tickers.txt')
    print(f'Séance retenue {sessions[-1]:%Y-%m-%d} ; téléchargement des clôtures ajustées.',flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        frames = list(pool.map(lambda t: history(t,sessions),[*tickers,'^GSPC','^VIX']))
    market = pd.DataFrame({'date':sessions,'sp500':frames[-2].close,'vix':frames[-1].close})
    panel = compute_features(pd.concat(frames[:-2],ignore_index=True),market,feature_set)
    batch = panel.loc[panel.date==sessions[-1]].copy()
    if set(batch.ticker)!=set(tickers) or not np.isfinite(batch[feature_columns(feature_set)]).all().all():
        raise ValueError('Séance incomplète : vérifier les cours et les indicateurs')
    dest = root/'data/processed/seance.parquet'
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists() and pd.read_parquet(dest,columns=['date']).date.max()>sessions[-1]:
        raise ValueError('Un lot plus récent existe déjà')
    with NamedTemporaryFile(dir=dest.parent,suffix='.parquet',delete=False) as tmp:
        staging = Path(tmp.name)
    try:
        batch.to_parquet(staging,index=False)
        os.replace(staging,dest)
    finally:
        staging.unlink(missing_ok=True)
    print(f'{dest} : {len(batch)} actions ; prochaine séance {cal.next_session(sessions[-1]):%Y-%m-%d}')


if __name__=='__main__':
    prepare()
