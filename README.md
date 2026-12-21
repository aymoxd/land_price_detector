# Estimateur de prix foncier

Prédisez le prix au mètre carré (MAD) d'un terrain.

## Installation
    pip install -r requirements.txt

## Exécution (depuis ce dossier)
    python scripts/clean_data.py       # 1) nettoyer les données -> data/clean/land_clean.csv
    python scripts/train_models.py     # 2) entraîner 3 modèles  -> models/ + reports/figures/
    python app/app.py                  # 3) application web

Placez d'abord le fichier brut ici : data/raw/morocco_land_prices_fr.csv


Note : les données sont synthétiques (générées), pas de vraies annonces.
