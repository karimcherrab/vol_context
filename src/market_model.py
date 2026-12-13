
from pathlib import Path

import numpy as np
import pandas as pd


# ==========================================
# 1. Configuration
# ==========================================

from src.config import (
    PROCESSED_DIR,
    WINDOWS,
    TRADING_DAYS
)


INPUT_FILE = PROCESSED_DIR / "volatility.parquet"
OUTPUT_FILE = PROCESSED_DIR / "market_model.parquet"


# ==========================================
# 2. Chargement et validation des rendements
# ==========================================

def load_data():

    df = pd.read_parquet(INPUT_FILE)

    df.index = pd.to_datetime(df.index)
    df = df.sort_index()

    if df.index.has_duplicates or df.index.hasnans:
        raise ValueError("Dates invalides ou dupliquees")

    if len(df) < max(WINDOWS) + 1:
        raise ValueError("Historique insuffisant")

    cols = ["stock_return", "market_return"]

    df[cols] = df[cols].apply(
        pd.to_numeric, errors="raise"
    )

    if not df[cols].iloc[0].isna().all():
        raise ValueError(
            "La premiere ligne doit contenir deux NaN"
        )

    if not np.isfinite(
        df[cols].iloc[1:].to_numpy()
    ).all():
        raise ValueError(
            "Rendements manquants ou invalides"
        )

    return df


# ==========================================
# 3. Regression lineaire glissante
# ==========================================

def calculate_market_model(df):

    df = df.copy()

    y = df["stock_return"]
    x = df["market_return"]

    for n in WINDOWS:

        rx = x.rolling(n, min_periods=n)
        ry = y.rolling(n, min_periods=n)

        var_market = rx.var(ddof=1)
        var_stock = ry.var(ddof=1)

        covariance = ry.cov(x, ddof=1)

        # 1. Calcul de Beta
        beta = covariance / var_market.where(
            var_market > 0
        )

        # 2. Calcul de Alpha
        alpha = ry.mean() - beta * rx.mean()

        # 3. Variance expliquee par le marche
        explained = beta.pow(2) * var_market

        # 4. Variance residuelle
        residual = var_stock - explained

        # Corriger les erreurs d'arrondi numeriques
        tolerance = 1e-10 * var_stock.abs() + 1e-15

        if (residual < -tolerance).any():
            raise ValueError(
                f"Variance residuelle negative : {n}j"
            )

        residual = residual.clip(lower=0)

        # 5. Calcul de R2
        denominator = var_stock.where(var_stock > 0)

        r2 = (
            explained / denominator
        ).clip(0, 1)

        residual_share = (
            residual / denominator
        ).clip(0, 1)

        # Sauvegarder les indicateurs
        df[f"alpha_{n}"] = alpha
        df[f"beta_{n}"] = beta
        df[f"r2_{n}"] = r2

        df[f"total_var_{n}"] = var_stock
        df[f"market_var_{n}"] = explained
        df[f"residual_var_{n}"] = residual

        # Proportions de variance
        df[f"market_share_{n}"] = r2
        df[f"residual_share_{n}"] = residual_share

        # Volatilite systematique annualisee
        df[f"systematic_vol_{n}"] = np.sqrt(
            explained * TRADING_DAYS
        )

        # Volatilite specifique annualisee
        df[f"specific_vol_{n}"] = np.sqrt(
            residual * TRADING_DAYS
        )

    return df


# ==========================================
# 4. Verification mathematique
# ==========================================

def validate_results(df):

    print("\n--- Validation du modele ---")

    for n in WINDOWS:

        valid = df[f"beta_{n}"].notna()

        if not valid.any():
            raise ValueError(
                f"Aucune regression valide : {n}j"
            )

        total = df.loc[
            valid, f"total_var_{n}"
        ]

        explained = df.loc[
            valid, f"market_var_{n}"
        ]

        residual = df.loc[
            valid, f"residual_var_{n}"
        ]

        # Verification 1 :
        # Variance totale = expliquee + residuelle

        if not np.allclose(
            total,
            explained + residual,
            rtol=1e-9,
            atol=1e-15
        ):
            raise ValueError(
                f"Decomposition incorrecte : {n}j"
            )

        # Verification 2 :
        # Part marche + part specifique = 100 %

        r2 = df.loc[valid, f"r2_{n}"].dropna()

        shares = (
            r2
            + df.loc[r2.index, f"residual_share_{n}"]
        )

        if not np.allclose(
            shares, 1.0, atol=1e-9
        ):
            raise ValueError(
                f"Parts de variance incorrectes : {n}j"
            )

        # Verification 3 :
        # Coherence avec la volatilite de l'etape 4

        expected = df.loc[
            valid, f"stock_vol_{n}"
        ].pow(2)

        actual = total * TRADING_DAYS

        if not np.allclose(
            expected,
            actual,
            rtol=1e-9,
            atol=1e-12
        ):
            raise ValueError(
                f"Incoherence avec l'etape 4 : {n}j"
            )

        print(
            f"Fenetre {n}j : OK "
            f"({valid.sum()} regressions)"
        )


# ==========================================
# 5. Affichage des resultats
# ==========================================

def display_results(df):

    latest = df.iloc[-1]

    rows = []

    for n in WINDOWS:

        rows.append({

            "Fenetre": n,

            "Alpha/j":
                f"{latest[f'alpha_{n}']:.4%}",

            "Beta":
                f"{latest[f'beta_{n}']:.4f}",

            "R2":
                f"{latest[f'r2_{n}']:.2%}",

            "Var. totale":
                f"{latest[f'total_var_{n}']:.8f}",

            "Var. marche":
                f"{latest[f'market_var_{n}']:.8f}",

            "Var. residuelle":
                f"{latest[f'residual_var_{n}']:.8f}",

            "Part marche":
                f"{latest[f'market_share_{n}']:.2%}",

            "Part specifique":
                f"{latest[f'residual_share_{n}']:.2%}"
        })

    print("\n--- Analyse du risque de marche ---")
    print("Date :", df.index[-1].date())

    print(
        pd.DataFrame(rows).to_string(index=False)
    )


# ==========================================
# 6. Pipeline principal
# ==========================================

def main():

    df = load_data()

    df = calculate_market_model(df)

    validate_results(df)

    display_results(df)

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_parquet(OUTPUT_FILE)

    print("\n--- Sauvegarde ---")
    print("Fichier :", OUTPUT_FILE)
    print("Nombre de lignes :", len(df))
    print("Nombre de colonnes :", len(df.columns))

    print("\nEtape 6 terminee avec succes.")

    return df


if __name__ == "__main__":
    main()
