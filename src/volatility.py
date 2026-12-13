
from pathlib import Path
from bisect import bisect_right, insort

import numpy as np
import pandas as pd

from bisect import bisect_right, insort


from src.config import (
    PROCESSED_DIR,
    WINDOWS,
    TRADING_DAYS,
    MIN_HISTORY,
    QUANTILES
)

# 1. Configuration

INPUT_FILE = PROCESSED_DIR / "aligned_prices.parquet"
VOL_FILE = PROCESSED_DIR / "volatility.parquet"
CONTEXT_FILE = PROCESSED_DIR / "volatility_context.parquet"
CONE_FILE = PROCESSED_DIR / "volatility_cone.parquet"

ASSETS = ("stock", "market")

#  Chargement et validation des prix

def load_data():

    df = pd.read_parquet(INPUT_FILE)

    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    df.index.name = "Date"

    if df.index.has_duplicates or df.index.hasnans:
        raise ValueError("Dates invalides ou dupliquées")

    df = df[["stock_price", "market_price"]].apply(
        pd.to_numeric, errors="raise"
    )

    if (
        not np.isfinite(df.to_numpy()).all()
        or (df <= 0).any().any()
    ):
        raise ValueError("Prix manquants ou invalides")

    if len(df) < max(WINDOWS) + MIN_HISTORY + 1:
        raise ValueError("Historique insuffisant pour le contexte")

    return df


#  rendements et volatilités

def calculate_volatility(df):

    df = df.copy()

    # Rendements logarithmiques
    for asset in ASSETS:

        df[f"{asset}_return"] = np.log(
            df[f"{asset}_price"]
        ).diff()

    # Volatilités annualisées
    for window in WINDOWS:

        for asset in ASSETS:

            df[f"{asset}_vol_{window}"] = (
                df[f"{asset}_return"]
                .rolling(window, min_periods=window)
                .std(ddof=1)
                * np.sqrt(TRADING_DAYS)
            )

    return df


# Percentile historique sans données futures

def historical_percentile(series):

    history = []

    result = np.full(len(series), np.nan)

    for i, current in enumerate(
        series.to_numpy(dtype=float)
    ):

        if not np.isfinite(current):
            continue

        if len(history) >= MIN_HISTORY:

            rank = bisect_right(history, current)

            result[i] = (
                100.0 * rank / len(history)
            )

        # Ajouter la valeur actuelle uniquement
        # après le calcul de son percentile
        insort(history, current)

    return pd.Series(
        result,
        index=series.index
    )


#Identification du régime de volatilité

def classify_regime(percentile):

    if pd.isna(percentile):
        return pd.NA

    if percentile < 25:
        return "Faible"

    if percentile < 75:
        return "Normale"

    if percentile < 90:
        return "Élevée"

    return "Exceptionnelle"



#  Analyse du contexte historique

def calculate_context(df):

    df = df.copy()

    for asset in ASSETS:

        for window in WINDOWS:

            col = f"{asset}_vol_{window}"

            vol = df[col]

            # 1. Médiane historique
            # shift(1) exclut la valeur actuelle
            median = (
                vol.shift(1)
                .expanding(min_periods=MIN_HISTORY)
                .median()
            )

            # 2. Percentile historique
            percentile = historical_percentile(vol)

            # 3. Sauvegarder la médiane
            df[f"{col}_median"] = median

            # 4. Sauvegarder le percentile
            df[f"{col}_percentile"] = percentile

            # 5. Ratio volatilité / médiane
            df[f"{col}_ratio"] = vol.div(
                median.where(median > 0)
            )

            # 6. Régime de volatilité
            df[f"{col}_regime"] = (
                percentile
                .map(classify_regime)
                .astype("string")
            )

    return df



# Calcul du cône de volatilité


def calculate_volatility_cone(df, as_of=None):

    date = (
        df.index[-1]
        if as_of is None
        else pd.Timestamp(as_of)
    )

    if date not in df.index:
        raise ValueError(
            "La date du cône doit être une séance disponible"
        )

    # Utiliser uniquement les données antérieures
    past = df.loc[df.index < date]

    rows = []

    for asset in ASSETS:

        for window in WINDOWS:

            col = f"{asset}_vol_{window}"

            history = past[col].dropna()

            current = df.loc[date, col]

            row = {
                "date": date,
                "asset": asset,
                "window": window,
                "n_history": len(history),
                "current_vol": current
            }

            # Calcul des quantiles historiques
            for q in QUANTILES:

                row[f"p{q:02d}"] = (
                    history.quantile(q / 100)
                    if len(history) >= MIN_HISTORY
                    else np.nan
                )

            rows.append(row)

    return pd.DataFrame(rows)



# Affichage des résultats

def display_results(df, cone):

    latest = df.iloc[-1]

    rows = []

    for asset in ASSETS:

        for window in WINDOWS:

            col = f"{asset}_vol_{window}"

            rows.append({
                "Actif": (
                    "SMA Solar"
                    if asset == "stock"
                    else "DAX"
                ),

                "Fenêtre": window,

                "Volatilité": (
                    f"{latest[col]:.2%}"
                ),

                "Médiane": (
                    f"{latest[f'{col}_median']:.2%}"
                ),

                "Percentile": (
                    f"{latest[f'{col}_percentile']:.2f}"
                ),

                "Ratio": (
                    f"{latest[f'{col}_ratio']:.2f}x"
                ),

                "Régime": latest[f"{col}_regime"]
            })

    print("\n--- Contexte historique ---")
    print("Date :", df.index[-1].date())

    print(
        pd.DataFrame(rows).to_string(index=False)
    )

    print("\n--- Cône de volatilité ---")

    percent_cols = [
        f"p{q:02d}" for q in QUANTILES
    ] + ["current_vol"]

    formatters = {
        col: "{:.2%}".format
        for col in percent_cols
    }

    print(
        cone.drop(columns="date").to_string(
            index=False,
            formatters=formatters
        )
    )



#  Pipeline principal


def main():

    # Charger les prix
    prices = load_data()

    # Étape 4
    volatility = calculate_volatility(prices)

    # Étape 5
    context = calculate_context(volatility)

    # Calculer le cône de volatilité
    cone = calculate_volatility_cone(context)

    # Afficher les résultats
    display_results(context, cone)

    # Créer le dossier processed
    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Sauvegarder les résultats
    volatility.to_parquet(VOL_FILE)

    context.to_parquet(CONTEXT_FILE)

    cone.to_parquet(
        CONE_FILE,
        index=False
    )

    print("\n--- Sauvegarde ---")

    for path in (VOL_FILE, CONTEXT_FILE, CONE_FILE):
        print(path)

    print("\nÉtapes 4 et 5 terminées avec succès.")

    return context, cone


if __name__ == "__main__":
    main()
