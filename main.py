import argparse
import subprocess
import sys

from src import (
    data,
    volatility,
    market_model,
    events,
    recovery,
    narrative,
    charts
)

from src.config import BASE_DIR, RAW_DIR

from src.get_data import ASSETS, download_data


# ==========================================
# 1. Pipeline principal
# ==========================================

def run_pipeline(refresh=False):

    # Vérification des fichiers existants

    files = [
        RAW_DIR / f"{name}.parquet"
        for name in ASSETS
    ]

    # Téléchargement des données

    if refresh or not all(
        path.is_file() for path in files
    ):

        print("Téléchargement des données...")

        download_data()

    else:

        print("Utilisation des données locales.")

    # Nettoyage et alignement

    data.prepare_data()

    # Calcul des volatilités

    volatility.main()

    # Modèle de marché

    market_model.main()

    # Détection des événements

    events.main()

    # Analyse des durées

    recovery.main()

    # Génération du diagnostic

    narrative.main()

    # Génération des graphiques

    charts.main()

    print("Pipeline terminé avec succès.")


# ==========================================
# 2. Gestion des commandes
# ==========================================

def main():

    parser = argparse.ArgumentParser(
        description="Vol Context"
    )

    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Actualiser les prix"
    )

    parser.add_argument(
        "--app",
        action="store_true",
        help="Ouvrir le dashboard"
    )

    args = parser.parse_args()

    run_pipeline(refresh=args.refresh)

    # Lancement du dashboard

    if args.app:

        subprocess.run(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                "app.py"
            ],
            cwd=BASE_DIR,
            check=True
        )


# ==========================================
# 3. Point d'entrée
# ==========================================

if __name__ == "__main__":
    main()