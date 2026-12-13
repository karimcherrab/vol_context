from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    PROCESSED_DIR,
    WINDOWS,
    MIN_HISTORY,
    ENTRY_PERCENTILE,
    EXIT_QUANTILE
)


INPUT_FILE = PROCESSED_DIR / "volatility_context.parquet"
OUTPUT_FILE = PROCESSED_DIR / "volatility_events.parquet"

ASSETS = ("stock", "market")

COLUMNS = [
    "asset", "window", "start_date", "peak_date", "end_date",
    "last_date", "status", "entry_vol", "entry_percentile",
    "entry_p90", "return_threshold", "peak_vol", "last_vol",
    "duration_sessions", "max_drawdown", "vol_drawdown",
]


def load_data():
    df = pd.read_parquet(INPUT_FILE)
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    if df.empty or df.index.has_duplicates or df.index.hasnans:
        raise ValueError("Historique vide ou dates invalides")

    for asset in ASSETS:
        price = f"{asset}_price"
        cols = [price]
        for n in WINDOWS:
            col = f"{asset}_vol_{n}"
            cols += [col, f"{col}_percentile"]
        df[cols] = df[cols].apply(pd.to_numeric, errors="raise")
        if not np.isfinite(df[price]).all() or (df[price] <= 0).any():
            raise ValueError(f"Prix invalides : {asset}")
        for n in WINDOWS:
            vol = df[f"{asset}_vol_{n}"]
            pct = df[f"{asset}_vol_{n}_percentile"]
            for s in (vol, pct):
                values = s.dropna()
                if values.empty or not np.isfinite(values).all():
                    raise ValueError(f"Serie invalide : {s.name}")
                if s.loc[values.index[0]:].isna().any():
                    raise ValueError(f"Trou dans la serie : {s.name}")
            if (vol.dropna() < 0).any() or not pct.dropna().between(0, 100).all():
                raise ValueError(f"Volatilite ou percentile invalide : {asset} {n}")
            if (pct.notna() & vol.isna()).any():
                raise ValueError("Percentile sans volatilite")
    return df


def detect_events(df, asset, window):
    col = f"{asset}_vol_{window}"
    vol = df[col]
    pct = df[f"{col}_percentile"]
    price = df[f"{asset}_price"]

    # Seuils calcules uniquement avec les observations avant t.
    past = vol.shift(1).expanding(min_periods=MIN_HISTORY)
    p90 = past.quantile(ENTRY_PERCENTILE / 100)
    exit_threshold = past.quantile(EXIT_QUANTILE)

    events = []
    event = None

    for i, date in enumerate(df.index):
        v, p, px = vol.iat[i], pct.iat[i], price.iat[i]
        if event is None:
            threshold = exit_threshold.iat[i]
            if not (np.isfinite(v) and np.isfinite(p)
                    and p >= ENTRY_PERCENTILE
                    and np.isfinite(threshold)):
                continue

            event = {
                "asset": asset, "window": window,
                "start_date": date, "peak_date": date,
                "end_date": pd.NaT, "last_date": date,
                "status": "open", "entry_vol": v,
                "entry_percentile": p, "entry_p90": p90.iat[i],
                "return_threshold": threshold,
                "peak_vol": v, "last_vol": v,
                "duration_sessions": 1,
                "max_drawdown": 0.0, "vol_drawdown": 0.0,
            }
            start_i = i
            running_price_peak = px
            continue  # pas de fermeture le jour meme de l'ouverture

        # Mise a jour de l'episode existant, y compris le jour de fin.
        if v > event["peak_vol"]:
            event["peak_vol"] = v
            event["peak_date"] = date

        running_price_peak = max(running_price_peak, px)
        drawdown = 1 - px / running_price_peak
        event["max_drawdown"] = max(event["max_drawdown"], drawdown)
        event["last_date"] = date
        event["last_vol"] = v
        event["duration_sessions"] = i - start_i + 1
        peak = event["peak_vol"]
        event["vol_drawdown"] = 1 - v / peak if peak > 0 else np.nan

        # Le seuil reste celui memorise a l'ouverture.
        if v < event["return_threshold"]:
            event["end_date"] = date
            event["status"] = "closed"
            events.append(event)
            event = None

    if event is not None:
        events.append(event)  # episode censure a droite

    return events


def build_events(df):
    rows = []
    for asset in ASSETS:
        for window in WINDOWS:
            rows.extend(detect_events(df, asset, window))
    events = pd.DataFrame(rows, columns=COLUMNS)
    for col in ("start_date", "peak_date", "end_date", "last_date"):
        events[col] = pd.to_datetime(events[col])
    if not events.empty:
        events = events.sort_values(["asset", "window", "start_date"])
    return events.reset_index(drop=True)


def validate_events(events, df):
    for (asset, n), group in events.groupby(["asset", "window"]):
        previous_end = None
        for row in group.itertuples(index=False):
            assert row.entry_percentile >= ENTRY_PERCENTILE
            assert row.start_date <= row.peak_date <= row.last_date
            assert 0 <= row.max_drawdown <= 1
            assert row.peak_vol >= row.entry_vol
            assert row.peak_vol >= row.last_vol
            if previous_end is not None:
                assert row.start_date > previous_end
            segment = df.loc[row.start_date:row.last_date]
            assert len(segment) == row.duration_sessions
            if row.status == "closed":
                assert row.last_vol < row.return_threshold
                assert row.end_date == row.last_date
                previous_end = row.end_date
            else:
                assert pd.isna(row.end_date)
                assert row.last_date == df.index[-1]
        assert (group["status"] == "open").sum() <= 1
        if (group["status"] == "open").any():
            assert group.iloc[-1]["status"] == "open"
    print("Validation des episodes : OK")


def display_results(events):
    print("\n--- Episodes de volatilite ---")
    if events.empty:
        print("Aucun episode detecte.")
        return
    summary = events.groupby(["asset", "window", "status"]).size()
    print(summary.unstack(fill_value=0).reindex(columns=["closed", "open"], fill_value=0))
    closed = events[events["status"] == "closed"]
    print("\nDuree des episodes termines (seances) :")
    print(closed.groupby(["asset", "window"])["duration_sessions"].agg(["count", "median", "mean", "max"]).round(2))
    opened = events[events["status"] == "open"]
    print("\n--- Episodes encore ouverts ---")
    if opened.empty:
        print("Aucun episode ouvert.")
    else:
        cols = ["asset", "window", "start_date", "peak_date", "duration_sessions",
                "peak_vol", "last_vol", "return_threshold", "max_drawdown"]
        fmt = {c: "{:.2%}".format for c in ("peak_vol", "last_vol", "return_threshold", "max_drawdown")}
        print(opened[cols].to_string(index=False, formatters=fmt))


def main():
    df = load_data()
    events = build_events(df)
    validate_events(events, df)
    display_results(events)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    events.to_parquet(OUTPUT_FILE, index=False)
    print("\n--- Sauvegarde ---")
    print("Fichier :", OUTPUT_FILE)
    print("Episodes :", len(events))
    print("Etape 7 terminee avec succes.")
    return events


if __name__ == "__main__":
    main()
