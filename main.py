import pandas as pd

# Charger le dataset
df = pd.read_csv("data/processed/features_final.csv")

# Extraire les compagnies uniques
airlines = sorted(df["airline"].dropna().unique())

# Affichage
print(f"Nombre de compagnies : {len(airlines)}\n")
for a in airlines:
    print(a)