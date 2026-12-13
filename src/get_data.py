import yfinance as yf

from src.config import RAW_DIR


# 1. Configuration des actifs

ASSETS = {
    "SMA_SOLAR": "S92.DE",
    "GDAXI": "^GDAXI"
}


# 2. Téléchargement des données

def download_data():

    prices = {}

    for name, ticker in ASSETS.items():

        df = yf.download(
            ticker,
            period="10y",
            interval="1d",
            auto_adjust=False,
            multi_level_index=False,
            progress=False
        )

        if df.empty:
            raise RuntimeError(
                f"Aucune donnée pour {ticker}"
            )

        prices[name] = df

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    for name, df in prices.items():

        df.to_parquet(
            RAW_DIR / f"{name}.parquet"
        )


# 3. Exécution individuelle

if __name__ == "__main__":
    download_data()