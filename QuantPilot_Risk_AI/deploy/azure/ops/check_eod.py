"""Private availability check. Never invoked by the production price cycle."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from risk_ai.input_validation import normalize_prices
from risk_ai.session_calendar import _nyse_schedule, session_pair

DEMO = ("AAPL", "MSFT", "TSLA")


def adjusted_bar(rows, ticker, day):
    bars = pd.DataFrame(rows)
    if len(bars) != 1 or bars.iloc[0]["date"] != day:
        raise ValueError("date absente, incorrecte ou dupliquée")
    # EODHD already expresses volume in split-adjusted units.
    factor = float(bars.iloc[0]["adjusted_close"]) / float(bars.iloc[0]["close"])
    if not 0 < factor < float("inf"):
        raise ValueError("ajustement invalide")
    bars["ticker"] = ticker
    for col in ("open", "high", "low", "close"):
        bars[col] = pd.to_numeric(bars[col]) * factor
    result = normalize_prices(bars)
    if result.iloc[0].volume <= 0:
        raise ValueError("volume invalide")
    return result


def fetch_demo(ticker, day):
    if ticker not in DEMO:
        raise ValueError("hors périmètre de la démo")
    response = requests.get(f"https://eodhd.com/api/eod/{ticker}.US",
                            params={"api_token": "demo", "fmt": "json", "from": day, "to": day},
                            timeout=12)
    response.raise_for_status()
    return adjusted_bar(response.json(), ticker, day)


def observe():
    now = pd.Timestamp.now(tz="UTC")
    calendar = _nyse_schedule(now.year)
    date = calendar.date[pd.to_datetime(calendar.close, utc=True) <= now].max()
    day = str(date.date())
    deadline = session_pair(date)["target_open_at_utc"]
    if now >= deadline:
        return {"day": day, "before_open": False}
    result = {"day": day, "started": now.isoformat(), "deadline": deadline.isoformat(),
              "valid": [], "errors": {}}
    digest = sha256()
    for ticker in DEMO:
        try:
            sample = fetch_demo(ticker, day)
        except (requests.RequestException, ValueError, TypeError, KeyError, ZeroDivisionError) as exc:
            result["errors"][ticker] = type(exc).__name__
            continue
        result["valid"].append(ticker)
        digest.update(sample.to_json(orient="records", double_precision=14).encode())
    finished = datetime.now(timezone.utc)
    result.update(finished=finished.isoformat(), before_open=finished < deadline)
    if len(result["valid"]) == len(DEMO):
        result["digest"] = digest.hexdigest()
    return result


if __name__ == "__main__":
    print(json.dumps(observe(), sort_keys=True), flush=True)
