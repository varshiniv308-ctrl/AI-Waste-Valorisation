
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "reports"

MATERIALS = [
    {"material": "Apple chip pomace", "category": "Food waste"},
    {"material": "Apple juice pomace", "category": "Food waste"},
    {"material": "Apple waste", "category": "Food waste"},
    {"material": "Beet pulp", "category": "Food waste"},
    {"material": "Brewery waste", "category": "Food waste"},
    {"material": "Coffee waste", "category": "Food waste"},
    {"material": "Food waste", "category": "Food waste"},
    {"material": "Food waste digestate", "category": "Food waste"},
    {"material": "Grape pomace", "category": "Food waste"},
    {"material": "Olive pomace", "category": "Food waste"},
    {"material": "Orange pomace", "category": "Food waste"},
    {"material": "Rotten apple", "category": "Food waste"},
    {"material": "Sweet potato waste", "category": "Food waste"},
    {"material": "Tomato waste", "category": "Food waste"},
    {"material": "Banana stalk", "category": "Agricultural residue"},
    {"material": "Corn stover", "category": "Agricultural residue"},
    {"material": "Corncob", "category": "Agricultural residue"},
    {"material": "Corncob residues", "category": "Agricultural residue"},
    {"material": "Empty fruit bunches", "category": "Agricultural residue"},
    {"material": "Maize straw", "category": "Agricultural residue"},
    {"material": "Opuntia ficus-indica cladodes", "category": "Agricultural residue"},
    {"material": "Tobacco stalk", "category": "Agricultural residue"},
    {"material": "Wheat straw", "category": "Agricultural residue"},
    {"material": "Rice husk", "category": "Agricultural residue"},
    {"material": "Sugarcane bagasse", "category": "Agricultural residue"},
    {"material": "Sugarcane leaves", "category": "Agricultural residue"},
    {"material": "Sugarcane tops", "category": "Agricultural residue"},
]


def build_catalogue():
    """Build a dataset-derived food and agricultural waste catalogue."""
    df = pd.DataFrame(MATERIALS)

    df["source_dataset"] = "BIO4AFRICA Machine learning database"
    df["source_sheet"] = "Database (MAIN)"
    df["composition"] = "Requires source-specific research verification"
    df["valuable_compounds"] = "Requires source-specific research verification"
    df["valorisation_routes"] = "Requires published evidence"
    df["nanotechnology"] = "Assess only where research evidence exists"
    df["ai_ml_relevance"] = "Feedstock characterisation and outcome analysis"
    df["evidence_status"] = "Dataset identification; literature evidence pending"

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = REPORT_DIR / "waste_material_catalogue.csv"
    json_path = REPORT_DIR / "waste_material_catalogue.json"

    df.to_csv(csv_path, index=False)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(df.to_dict(orient="records"), f, indent=4)

    print("WASTE MATERIAL CATALOGUE")
    print("Total materials:", len(df))
    print("Food waste:", int((df["category"] == "Food waste").sum()))
    print("Agricultural residues:", int(
        (df["category"] == "Agricultural residue").sum()
    ))
    print("CSV:", csv_path)
    print("JSON:", json_path)

    return df


if __name__ == "__main__":
    build_catalogue()
