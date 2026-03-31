"""
Prepare CRC (Colorectal Cancer) data for MuloAD pipeline.

Mapping:
  View 1 (mRNA)            -> CRC species
  View 2 (DNA methylation) -> CRC enzyme  
  View 3 (miRNA)           -> CRC pathway

Creates datasets for:
  - CRC/         : Global (all countries)
  - CRC_AUT/     : Austria only
  - CRC_IND/     : India only
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


CRC_FILES_DIR = os.path.join(os.path.dirname(__file__), "CRC_Files")
SPECIES_FILE = os.path.join(CRC_FILES_DIR, "CRC_species_features_w_countries (3).csv")
ENZYME_FILE = os.path.join(CRC_FILES_DIR, "CRC_enzyme_features_w_countries (3).csv")
PATHWAY_FILE = os.path.join(CRC_FILES_DIR, "CRC_pathway_features_w_countries (3).xlsx")

TEST_RATIO = 0.2
RANDOM_STATE = 42


def load_data():
    """Load all three omics files and return aligned DataFrames."""
    # Species: columns = study_condition, country, features...
    species = pd.read_csv(SPECIES_FILE)
    species.columns = species.columns.str.strip().str.replace('"', '')

    # Enzyme: first column is an unnamed index
    enzyme = pd.read_csv(ENZYME_FILE)
    if enzyme.columns[0] == '' or enzyme.columns[0].startswith('Unnamed'):
        enzyme = enzyme.drop(columns=enzyme.columns[0])
    enzyme.columns = enzyme.columns.str.strip().str.replace('"', '')

    # Pathway: xlsx, columns = class, features...  (no country column)
    pathway = pd.read_excel(PATHWAY_FILE, engine='openpyxl')
    pathway.columns = pathway.columns.str.strip()

    print(f"Species:  {species.shape[0]} samples, {species.shape[1]-2} features")
    print(f"Enzyme:   {enzyme.shape[0]} samples, {enzyme.shape[1]-2} features")
    print(f"Pathway:  {pathway.shape[0]} samples, {pathway.shape[1]-1} features")

    assert species.shape[0] == enzyme.shape[0] == pathway.shape[0], \
        "Sample counts do not match across omics files!"

    # Unify labels: CRC/pos -> 1, control/neg -> 0
    label_map_species = {'CRC': 1, 'control': 0}
    label_map_pathway = {'pos': 1, 'neg': 0}

    labels_species = species['study_condition'].map(label_map_species).values
    labels_enzyme = enzyme['study_condition'].map(label_map_species).values
    labels_pathway = pathway['class'].map(label_map_pathway).values

    assert np.array_equal(labels_species, labels_enzyme), \
        "Species and enzyme labels don't match!"
    assert np.array_equal(labels_species, labels_pathway), \
        "Species and pathway labels don't match!"

    labels = labels_species
    countries = species['country'].values

    # Extract feature matrices
    species_feat = species.drop(columns=['study_condition', 'country']).values.astype(float)
    enzyme_feat = enzyme.drop(columns=['study_condition', 'country']).values.astype(float)
    pathway_feat = pathway.drop(columns=['class']).values.astype(float)

    # Feature names
    species_featnames = list(species.drop(columns=['study_condition', 'country']).columns)
    enzyme_featnames = list(enzyme.drop(columns=['study_condition', 'country']).columns)
    pathway_featnames = list(pathway.drop(columns=['class']).columns)

    return (labels, countries,
            species_feat, enzyme_feat, pathway_feat,
            species_featnames, enzyme_featnames, pathway_featnames)


def save_dataset(out_folder, labels, feat1, feat2, feat3,
                 featnames1, featnames2, featnames3):
    """Save data in MuloAD expected format."""
    os.makedirs(out_folder, exist_ok=True)

    n = len(labels)
    if n < 10:
        print(f"  WARNING: Only {n} samples — too few for meaningful training. Skipping.")
        return False

    # Stratified train/test split
    idx_tr, idx_te = train_test_split(
        np.arange(n), test_size=TEST_RATIO,
        stratify=labels, random_state=RANDOM_STATE
    )

    labels_tr = labels[idx_tr]
    labels_te = labels[idx_te]

    print(f"  Train: {len(idx_tr)} (pos={sum(labels_tr)}, neg={len(labels_tr)-sum(labels_tr)})")
    print(f"  Test:  {len(idx_te)} (pos={sum(labels_te)}, neg={len(labels_te)-sum(labels_te)})")

    # Save labels
    np.savetxt(os.path.join(out_folder, "labels_tr.csv"), labels_tr, delimiter=',', fmt='%d')
    np.savetxt(os.path.join(out_folder, "labels_te.csv"), labels_te, delimiter=',', fmt='%d')

    # Save feature matrices and feature names for each view
    for view_idx, (feat, featnames) in enumerate(
        [(feat1, featnames1), (feat2, featnames2), (feat3, featnames3)], start=1
    ):
        np.savetxt(os.path.join(out_folder, f"{view_idx}_tr.csv"),
                   feat[idx_tr], delimiter=',', fmt='%.6f')
        np.savetxt(os.path.join(out_folder, f"{view_idx}_te.csv"),
                   feat[idx_te], delimiter=',', fmt='%.6f')
        with open(os.path.join(out_folder, f"{view_idx}_featname.csv"), 'w') as f:
            for name in featnames:
                f.write(f"{name}\n")

    # README
    with open(os.path.join(out_folder, "README.md"), 'w') as f:
        f.write(f"# CRC Dataset ({os.path.basename(out_folder)})\n\n")
        f.write("Labels: 0 = Control (neg), 1 = CRC (pos)\n\n")
        f.write(f"View 1: Species ({len(featnames1)} features)\n")
        f.write(f"View 2: Enzyme ({len(featnames2)} features)\n")
        f.write(f"View 3: Pathway ({len(featnames3)} features)\n\n")
        f.write(f"Total samples: {n} (Train: {len(idx_tr)}, Test: {len(idx_te)})\n")

    print(f"  Saved to {out_folder}")
    return True


def main():
    print("Loading CRC data...")
    (labels, countries,
     species_feat, enzyme_feat, pathway_feat,
     species_fn, enzyme_fn, pathway_fn) = load_data()

    print(f"\nTotal samples: {len(labels)}")
    print(f"Labels: CRC={sum(labels)}, Control={len(labels)-sum(labels)}")
    unique_countries = np.unique(countries)
    print(f"Countries: {unique_countries}")
    for c in unique_countries:
        mask = countries == c
        print(f"  {c}: {sum(mask)} samples (CRC={sum(labels[mask])}, Control={sum(mask)-sum(labels[mask])})")

    # 1. Global dataset
    print("\n--- Global CRC Dataset ---")
    save_dataset("CRC", labels, species_feat, enzyme_feat, pathway_feat,
                 species_fn, enzyme_fn, pathway_fn)

    # 2. Population-specific datasets
    for pop in ["AUT", "IND"]:
        print(f"\n--- {pop} Population Dataset ---")
        mask = countries == pop
        if sum(mask) == 0:
            print(f"  No samples found for {pop}!")
            continue
        save_dataset(
            f"CRC_{pop}",
            labels[mask],
            species_feat[mask], enzyme_feat[mask], pathway_feat[mask],
            species_fn, enzyme_fn, pathway_fn
        )


if __name__ == "__main__":
    main()
