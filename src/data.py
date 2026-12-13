
from pathlib import Path

import pandas as pd
import numpy as np
import exchange_calendars as xcals
from src.config import (
    PROCESSED_DIR,
    RAW_DIR

)



#  Nettoyage des données


def clean_data(df, name):
    """Nettoyer les données d'un actif financier."""

    df = df.copy()

    print(f"\n--- {name} ---")

    # Vérifier les valeurs manquantes
    print("Valeurs manquantes avant nettoyage :")
    print(df.isna().sum())

    # Normaliser les dates
    df.index = pd.to_datetime(df.index)
    df.index = df.index.tz_localize(None).normalize()
    df.index.name = "Date"

    # Supprimer les doublons
    duplicates = df.index.duplicated(keep="last")

    print("Doublons :", duplicates.sum())

    df = df.loc[~duplicates]

    # Trier les données par date
    df = df.sort_index()

    # Colonnes de prix
    price_columns = ["Open", "High", "Low", "Close"]

    if "Adj Close" in df.columns:
        price_columns.append("Adj Close")

    # Convertir les prix en valeurs numériques
    df[price_columns] = df[price_columns].apply(
        pd.to_numeric,
        errors="coerce"
    )

    # Vérifier que les prix sont positifs et finis
    valid = (
        np.isfinite(df[price_columns])
        & (df[price_columns] > 0)
    ).all(axis=1)

    # Vérifier la cohérence des prix OHLC
    valid &= (
        (
            df["High"]
            >= df[["Open", "Close", "Low"]].max(axis=1)
        )
        & (
            df["Low"]
            <= df[["Open", "Close"]].min(axis=1)
        )
    )

    print("Lignes avec prix invalides :", (~valid).sum())

    # Supprimer les lignes invalides
    df = df.loc[valid]

    # Supprimer les éventuelles valeurs manquantes restantes
    df = df.dropna()

    if df.empty:
        raise ValueError(f"Aucune donnée valide pour {name}")

    print("Nombre de lignes valides :", len(df))

    print("Valeurs manquantes après nettoyage :")
    print(df.isna().sum())

    return df


# ==========================================
# 3. Vérification des séances boursières
# ==========================================

def check_missing_sessions(df, name):
    """Identifier les séances boursières manquantes."""

    start = df.index.min()
    end = df.index.max()

    # Calendrier de la Bourse allemande Xetra
    calendar = xcals.get_calendar(
        "XETR",
        start=start - pd.Timedelta(days=7),
        end=end + pd.Timedelta(days=7)
    )

    # Récupérer les séances attendues
    expected_dates = calendar.sessions_in_range(
        start,
        end
    )

    expected_dates = expected_dates.tz_localize(None)

    # Identifier les séances manquantes
    missing = expected_dates.difference(df.index)

    print(f"\n{name} - Séances manquantes : {len(missing)}")

    if len(missing) > 0:
        print(missing.strftime("%Y-%m-%d").tolist())

    return missing


# ==========================================
# 4. Alignement du titre et du marché
# ==========================================

def align_data(stock, market):
    """Aligner le titre et le marché sur les mêmes dates."""

    # Utiliser les prix ajustés lorsqu'ils sont disponibles
    stock_column = (
        "Adj Close"
        if "Adj Close" in stock.columns
        else "Close"
    )

    market_column = (
        "Adj Close"
        if "Adj Close" in market.columns
        else "Close"
    )

    stock_prices = stock[stock_column].rename(
        "stock_price"
    )

    market_prices = market[market_column].rename(
        "market_price"
    )

    # Conserver uniquement les dates communes
    data = pd.concat(
        [stock_prices, market_prices],
        axis=1,
        join="inner"
    )

    data = data.dropna().sort_index()
    data.index.name = "Date"

    if data.empty:
        raise ValueError("Aucune date commune")

    print("\n--- Alignement ---")
    print("Séances communes :", len(data))
    print("Début :", data.index.min())
    print("Fin :", data.index.max())

    return data


# ==========================================
# 5. Sauvegarde des données nettoyées
# ==========================================

def save_data(stock, market, data):
    """Sauvegarder les données dans data/processed."""

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    stock_path = PROCESSED_DIR / "S92.DE_clean.parquet"
    market_path = PROCESSED_DIR / "GDAXI_clean.parquet"
    aligned_path = PROCESSED_DIR / "aligned_prices.parquet"

    # Sauvegarder SMA Solar nettoyé
    stock.to_parquet(stock_path)

    # Sauvegarder DAX nettoyé
    market.to_parquet(market_path)

    # Sauvegarder les données alignées
    data.to_parquet(aligned_path)

    print("\n--- Sauvegarde ---")
    print(f"SMA Solar : {stock_path}")
    print(f"DAX       : {market_path}")
    print(f"Alignées  : {aligned_path}")

    print("\nTous les fichiers ont été sauvegardés.")


# ==========================================
# 6. Pipeline principal
# ==========================================

def prepare_data():
    """Exécuter le pipeline de préparation des données."""

    # Charger les données brutes
    stock = pd.read_parquet(
        RAW_DIR / "SMA_SOLAR.parquet"
    )

    market = pd.read_parquet(
        RAW_DIR / "GDAXI.parquet"
    )

    # Nettoyer les deux DataFrames
    stock = clean_data(stock, "SMA Solar")
    market = clean_data(market, "DAX")

    # Vérifier les séances manquantes
    check_missing_sessions(stock, "SMA Solar")
    check_missing_sessions(market, "DAX")

    # Aligner les données
    data = align_data(stock, market)

    # Vérifier les séances après alignement
    missing = check_missing_sessions(
        data,
        "Données alignées"
    )

    if len(missing) > 0:
        print(
            "\nATTENTION : vérifier les séances manquantes "
            "avant de calculer les rendements."
        )

    # Sauvegarder les trois fichiers
    save_data(stock, market, data)

    # Afficher le résultat final
    print("\n--- Résumé final ---")

    print("SMA Solar :", len(stock), "lignes")
    print("DAX :", len(market), "lignes")
    print("Données alignées :", len(data), "lignes")
    print("Valeurs manquantes :", data.isna().sum().sum())

    print("\nAperçu des données :")
    print(data.head())

    print("\nPréparation terminée avec succès.")

    return data


# ==========================================
# 7. Exécution
# ==========================================

if __name__ == "__main__":
    prepare_data()
