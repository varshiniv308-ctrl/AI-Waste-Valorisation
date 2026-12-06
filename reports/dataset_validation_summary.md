# Block 2 Dataset Validation Summary

**Generated (UTC)**: `2026-12-05T11:12:31.473647+00:00`  
**Guarantees**: Original files preserved unmodified; missing values retained as `NaN` (never zero); no auto-corrections; no incompatible units or processes combined.

## Biomass Hydrothermal Conversion (`01_biomass_hydrothermal_conversion`)
- **Source**: https://github.com/transforming-chemistry/BiomassLignocellulose-HTL-HTT-HTC-Conversion-Data
- **License**: `CC-BY-4.0`
- **Verification Status**: `verified` | **ML-Ready (as-is)**: `False`
- **Process Type(s)**: Hydrothermal
- **Provenance**: 100% literature-derived compilation (186 unique DOIs, years 1982-2026).
- **Checksums**: `{'no_published_checksum': 43, 'verified': 1}` | **Tabular Files**: `8` (`8` sheets/tables, `3904` parsed rows, `136` duplicate rows, `0` whitespace-only cells)
- **Observed Units / Yield Bases**: % daf of feedstock, Mixed: Oil/Char on dry-basis; Gas on (biomass+solvent) basis; WSF by difference, db, dry lignin, mass% of dry feedstock (B_Y from C-basis; see extra), wt % daf of feed, wt % of dry feed, wt% daf ... (+71 more)
- **ML Eligibility Assessment**: Not globally ML-ready as a single pooled table: requires filtering to one process_subtype, one compatible yield_basis, and explicit handling of author-imputed features.
- **Dataset-Specific Scientific Flags**:
  - Multiple hydrothermal subtypes present (do not pool blindly): {'HTL': 2166, 'HTL_solvothermal': 994, 'HTC': 524, 'APR': 9}.
  - Observed 79 distinct yield_basis categories (e.g., dry feedstock vs daf); analysis/ML must stratify to a single compatible yield_basis.
  - Author-imputed feedstock columns detected: {'HHV_feedstock_imputed': 3664, 'Lignin_imputed': 254, 'cellulose_imputed': 1247, 'hemicellulose_imputed': 1286, 'N_imputed': 142, 'Ash_imputed': 11}.
- **Unresolved Limitations**:
  - Upstream authors pre-imputed several feedstock properties (flagged in *_imputed columns).
  - 89 rows exceed 105% lignocellulosic mass closure (LCH_closure_flag).
  - Carbon_yield_biooil_pct values are fractional (<=1.0) despite '_pct' suffix.
- **Flagged Tables/Sheets (7 of 8)**:
  - `01_biomass_hydrothermal_conversion\master_dataset.csv` (3693x145, miss=27.29%): suspicious_num=['sum_LCH_wt_pct: 211 value(s) > 100, max=125', 'sum_CHONSAsh_wt_pct: 2299 value(s) > 100, max=147.5', 'sum_CHONS_wt_pct: 315 value(s) > 100, max=102.6']; inconsistent_text=['Feedstock: 20 inconsistent label group(s)', 'atmosphere: 1 inconsistent label group(s)', 'solvent_or_medium: 1 inconsistent label group(s)']
  - `01_biomass_hydrothermal_conversion\notebooks\Samples_ingestion_notebooks\CSVs\Hita_2018_KraftLignin_NobleMetalCats.csv` (8x61, miss=31.15%): empty_cols=19
  - `01_biomass_hydrothermal_conversion\notebooks\Samples_ingestion_notebooks\CSVs\Portilla_2024_ACS_Omega_HTC.csv` (5x62, miss=36.13%): empty_cols=22
  - `01_biomass_hydrothermal_conversion\notebooks\Samples_ingestion_notebooks\CSVs\Puerto2024\SalcedoPuerto_2024_IKL_HTC_in.csv` (9x50, miss=38.0%): empty_cols=19
  - `01_biomass_hydrothermal_conversion\notebooks\Samples_ingestion_notebooks\CSVs\SalcedoPuerto_2024_IKL_HTC.csv` (9x65, miss=29.23%): empty_cols=19
  - `01_biomass_hydrothermal_conversion\notebooks\Samples_ingestion_notebooks\CSVs\Sharma_2021_Energies.csv` (7x63, miss=17.01%): empty_cols=9
  - `01_biomass_hydrothermal_conversion\notebooks\Samples_ingestion_notebooks\CSVs\Zhang_2024_Energies.csv` (28x63, miss=42.4%): empty_cols=20

## Food Waste Hydrothermal Conversion (`02_food_waste_hydrothermal_conversion`)
- **Source**: https://zenodo.org/records/6940211
- **License**: `CC-BY-4.0`
- **Verification Status**: `partially_verified` | **ML-Ready (as-is)**: `False`
- **Process Type(s)**: Hydrothermal Liquefaction (HTL)
- **Provenance**: Mixed origin in Resume: 60 primary experimental ('This work') + 183 literature-derived rows; Recycle has experimental aqueous-recycle runs.
- **Checksums**: `{'verified': 7}` | **Tabular Files**: `1` (`2` sheets/tables, `249` parsed rows, `2` duplicate rows, `0` whitespace-only cells)
- **ML Eligibility Assessment**: Blocked from ML: unresolved unit headers, dry/daf basis ambiguity, undocumented Method codes (1 vs 2), and mixed primary/literature origins.
- **Dataset-Specific Scientific Flags**:
  - Unresolved numeric Method codes in Resume: {2: 160, 1: 83} (no inline legend in workbook).
  - Unresolved yield definitions and missing unit headers in Resume ('Oil', 'Biocrude', 'Char', 'Gas', 'WaterPhase' lack explicit units and dry vs daf basis).
- **Unresolved Limitations**:
  - Mass-balance sum (Biocrude+Gas+WaterPhase) ranges from 87.45 to 115.32.
  - 5 .7z archives present and checksum-verified, not unpacked for tabular parsing.
  - Supplementary GC-MS report notes no calibration for quantification was performed (area % only).

## Food Waste Fermentation (`03_food_waste_fermentation`)
- **Source**: https://researchdata.bath.ac.uk/946/
- **License**: `CC-BY-4.0`
- **Verification Status**: `verified` | **ML-Ready (as-is)**: `False`
- **Process Type(s)**: Anaerobic Food Waste Fermentation (SBR)
- **Provenance**: 100% primary experimental lab-scale bioreactor dataset (duplicate SBRs across 3 regimes: HH/LO, LH/LO, LH/HO).
- **Checksums**: `{'no_published_checksum': 1}` | **Tabular Files**: `1` (`11` sheets/tables, `796` parsed rows, `0` duplicate rows, `0` whitespace-only cells)
- **Observed Units / Yield Bases**: gCOD/L, gCOD/L/d, % gCOD/gCOD_CA
- **ML Eligibility Assessment**: Not ML-ready: only 3 distinct experimental regimes (duplicate reactors); repeated time-series rows cause pseudoreplication if used as i.i.d. samples.
- **Dataset-Specific Scientific Flags**:
  - Only 3 independent operating conditions (HH/LO, LH/LO, LH/HO) tested in duplicate bioreactors.
  - Time-series monitoring rows (HHLO/LHLO/LHHO) and intra-cycle kinetics are autocorrelated repeated measures from the same 6 reactors and do NOT constitute independent i.i.d. ML samples.
- **Unresolved Limitations**:
  - No cryptographic checksum published by source repository (University of Bath).
- **Flagged Tables/Sheets (10 of 11)**:
  - `03_food_waste_fermentation\Dataset_De Groof 2020_Selecting fermentation products for food waste valorisation with HRT and OLR as the key operational parameters.xlsx` [`Feedstock`] (25x12, miss=20.67%): dup_cols=['avg', 'sd', '±']
  - `03_food_waste_fermentation\Dataset_De Groof 2020_Selecting fermentation products for food waste valorisation with HRT and OLR as the key operational parameters.xlsx` [`Operation`] (4x19, miss=34.21%): dup_cols=['a', 'avg', 'n', 'sd', '±']; empty_cols=2; inconsistent_text=['Unnamed: 0: 1 inconsistent label group(s)']
  - `03_food_waste_fermentation\Dataset_De Groof 2020_Selecting fermentation products for food waste valorisation with HRT and OLR as the key operational parameters.xlsx` [`Outcome`] (68x18, miss=41.09%): dup_cols=['a', 'avg', 'n', 'sd', '±']; empty_cols=2
  - `03_food_waste_fermentation\Dataset_De Groof 2020_Selecting fermentation products for food waste valorisation with HRT and OLR as the key operational parameters.xlsx` [`HHLO`] (48x130, miss=15.06%): dup_cols=['C1 (gCOD/L/d)', 'C2 (%)', 'C2 (gCOD/L/d)', 'C3 (%)', 'C3 (gCOD/L/d)', 'C4 (%)', 'C4 (gCOD/L/d)', 'C5 (%)', 'C5 (gCOD/L/d)', 'C6 (%)', 'C6 (gCOD/L/d)', 'C7 (gCOD/L/d)', 'C8 (gCOD/L/d)', 'Ethanol (gCOD/L/d)', 'Lactic acid (gCOD/L/d)', 'MCCA (C5-C8, gCOD/L/d)', 'Sum CA (gCOD/L/d)', 'VFA (C1-C4, gCOD/L/d)']; mixed_cols=['Work volume (L)', 'Substrate volume (L)', 'Flow rate (L/d)', 'HRT (days)', 'Substrate COD (gCOD/L)']
  - `03_food_waste_fermentation\Dataset_De Groof 2020_Selecting fermentation products for food waste valorisation with HRT and OLR as the key operational parameters.xlsx` [`LHLO`] (40x130, miss=19.96%): dup_cols=['C1 (gCOD/L/d)', 'C2 (%)', 'C2 (gCOD/L/d)', 'C3 (%)', 'C3 (gCOD/L/d)', 'C4 (%)', 'C4 (gCOD/L/d)', 'C5 (%)', 'C5 (gCOD/L/d)', 'C6 (%)', 'C6 (gCOD/L/d)', 'C7 (gCOD/L/d)', 'C8 (gCOD/L/d)', 'Ethanol (gCOD/L/d)', 'Lactic acid (gCOD/L/d)', 'MCCA (C5-C8, gCOD/L/d)', 'Sum CA (gCOD/L/d)', 'VFA (C1-C4, gCOD/L/d)']; empty_cols=6; mixed_cols=['Total (mL, STP)']
  - `03_food_waste_fermentation\Dataset_De Groof 2020_Selecting fermentation products for food waste valorisation with HRT and OLR as the key operational parameters.xlsx` [`LHHO`] (42x130, miss=15.16%): dup_cols=['C1 (gCOD/L/d)', 'C2 (%)', 'C2 (gCOD/L/d)', 'C3 (%)', 'C3 (gCOD/L/d)', 'C4 (%)', 'C4 (gCOD/L/d)', 'C5 (%)', 'C5 (gCOD/L/d)', 'C6 (%)', 'C6 (gCOD/L/d)', 'C7 (gCOD/L/d)', 'C8 (gCOD/L/d)', 'Ethanol (gCOD/L/d)', 'Lactic acid (gCOD/L/d)', 'MCCA (C5-C8, gCOD/L/d)', 'Sum CA (gCOD/L/d)', 'VFA (C1-C4, gCOD/L/d)']
  - `03_food_waste_fermentation\Dataset_De Groof 2020_Selecting fermentation products for food waste valorisation with HRT and OLR as the key operational parameters.xlsx` [`Kinetics - LHLO`] (24x18, miss=2.31%): mixed_cols=['Replicate']
  - `03_food_waste_fermentation\Dataset_De Groof 2020_Selecting fermentation products for food waste valorisation with HRT and OLR as the key operational parameters.xlsx` [`Kinetics - HHLO`] (9x21, miss=20.11%): mixed_cols=['Replicate']
  - `03_food_waste_fermentation\Dataset_De Groof 2020_Selecting fermentation products for food waste valorisation with HRT and OLR as the key operational parameters.xlsx` [`Kinetics - LHHO`] (28x21, miss=14.63%): mixed_cols=['Replicate']
  - `03_food_waste_fermentation\Dataset_De Groof 2020_Selecting fermentation products for food waste valorisation with HRT and OLR as the key operational parameters.xlsx` [`OTU_table`] (469x40, miss=18.03%): dup_cols=['I_HHLO_1_1']

## Food Waste Gasification (`04_food_waste_gasification`)
- **Source**: https://data.mendeley.com/datasets/ht2tmjxvf9/1
- **License**: `CC BY NC 3.0`
- **Verification Status**: `verified` | **ML-Ready (as-is)**: `False`
- **Process Type(s)**: Food Waste Steam Gasification (700 C, 800 C)
- **Provenance**: 100% primary experimental steam gasification of single-batch kitchen food waste (BSS 8-10 mesh).
- **Checksums**: `{'verified': 8}` | **Tabular Files**: `8` (`113` sheets/tables, `6980` parsed rows, `21` duplicate rows, `6` whitespace-only cells)
- **Observed Units / Yield Bases**: m3/kg biomass, wt% / % raw sample, MJ/Nm3
- **ML Eligibility Assessment**: Not ML-ready: single feedstock lot (no compositional variance), only 2 temperatures, small independent run count, and unresolved raw mass-balance anomalies.
- **Dataset-Specific Scientific Flags**:
  - Licensing restriction preserved: CC BY NC 3.0 (Non-Commercial use only).
  - Anomalous negative mass/flow entries preserved without modification in 26 sheet(s): 04_food_waste_gasification\FWG Material Balance and Temperature Profile @800 C.xlsx [FWG8-10 SR0.5 (30) 17.3.20]: Raw negative numeric cells observed: r5c8 (N2 flow): -257.37899999999996; r6c8 (Steam Flow): -258.19399999999996; r6c10 (Steam Flow): -856.9048488267896; r12c4 (LS Large Size): -124.05399999999999; r13c4 (SS Small Size): -133.582 | 04_food_waste_gasification\FWG Gas Flow Rate@700 C.xlsx [FWG SR 0.23 11.10.19]: Raw negative numeric cells observed: r16c10 (): -0.5199999999999999; r16c11 (): -0.00052; r16c12 (): -0.01721911321566939; r17c10 (): -0.42999999999999994; r17c11 (): -0.00042999999999999994; r17c12 (): -0.01423888208218815; r18c10 (): -0.5999999999999999; r18c11 (): -0.0005999999999999998
  - Cross-workbook sample-weight discrepancy preserved: ~130.13 g vs ~30.13 g recorded across 700 C Gas Flow Rate vs Material Balance sheets for matching run dates.
- **Unresolved Limitations**:
  - Single feedstock composition (zero feedstock variance) and only 2 reactor temperatures (700 C, 800 C).
  - Multi-block Excel layout with trailing 1,000-row empty grids and unstandardized headers.
- **Flagged Tables/Sheets (106 of 113)**:
  - `04_food_waste_gasification\FWG Gas Flow Rate@700 C.xlsx` [`FWG SR 0.46 5.10.19`] (57x7, miss=29.07%): dup_cols=['GFM Rotation']; mixed_cols=['GFM Rotation.2']
  - `04_food_waste_gasification\FWG Gas Flow Rate@700 C.xlsx` [`FWG SR 0.23 11.10.19`] (87x13, miss=44.03%): dup_cols=['GFM Rotation']; empty_cols=1; suspicious_num=['Gas Flow Rate (litters) : 15 negative value(s), min=-0.6', 'Gas Flow Rate (m3) : 15 negative value(s), min=-0.0006', 'Gas Yield (m3/Kg): 15 negative value(s), min=-0.01987']
  - `04_food_waste_gasification\FWG Gas Flow Rate@700 C.xlsx` [`FWG SR 0.69 9.10.19`] (87x17, miss=60.04%): dup_cols=['GFM Rotation']; empty_cols=1; mixed_cols=['Unnamed: 13']
  - `04_food_waste_gasification\FWG Gas Flow Rate@700 C.xlsx` [`FWG SR 0.46 10.10.19`] (87x19, miss=64.97%): dup_cols=['GFM Rotation']; empty_cols=1
  - `04_food_waste_gasification\FWG Gas Flow Rate@700 C.xlsx` [`FWG SR 0.115 18.10.19`] (88x15, miss=25.38%): dup_cols=['GFM Rotation']
  - `04_food_waste_gasification\FWG Gas Flow Rate@700 C.xlsx` [`FWG SR 0.23 4.11.19`] (88x13, miss=43.88%): dup_cols=['GFM Rotation']
  - `04_food_waste_gasification\FWG Gas Flow Rate@700 C.xlsx` [`FWG SR 0.172 6.11.19`] (88x13, miss=42.05%): dup_cols=['GFM Rotation']; suspicious_num=['Gas Flow Rate (litters) : 1 negative value(s), min=-1.67', 'Gas Flow Rate (m3) : 1 negative value(s), min=-0.00167', 'Gas Yield (m3/Kg): 1 negative value(s), min=-0.05543']
  - `04_food_waste_gasification\FWG Gas Flow Rate@700 C.xlsx` [`FWG SR 0.115 9.11.19`] (88x13, miss=39.16%): dup_cols=['GFM Rotation']; suspicious_num=['Gas Flow Rate (litters) : 4 negative value(s), min=-1', 'Gas Flow Rate (m3) : 4 negative value(s), min=-0.001', 'Gas Yield (m3/Kg): 4 negative value(s), min=-0.03307']
  - `04_food_waste_gasification\FWG Gas Flow Rate@700 C.xlsx` [`FWG SR 0.575 10.11.19`] (88x13, miss=35.58%): dup_cols=['GFM Rotation']; suspicious_num=['Gas Flow Rate (litters) : 7 negative value(s), min=-0.15', 'Gas Flow Rate (m3) : 7 negative value(s), min=-0.00015', 'Gas Yield (m3/Kg): 7 negative value(s), min=-0.004958']
  - `04_food_waste_gasification\FWG Gas Flow Rate@700 C.xlsx` [`FWG SR 0.2875 11.11.19`] (88x13, miss=41.87%): dup_cols=['GFM Rotation']; suspicious_num=['Gas Flow Rate (litters) : 37 negative value(s), min=-1.58', 'Gas Flow Rate (m3) : 37 negative value(s), min=-0.00158', 'Gas Yield (m3/Kg): 37 negative value(s), min=-0.05252']
  - `04_food_waste_gasification\FWG Gas Flow Rate@700 C.xlsx` [`FWG SR 0.2875R 14.11.19`] (88x13, miss=27.71%): dup_cols=['GFM Rotation']; empty_cols=2; mixed_cols=['GFM Rotation']; suspicious_num=['Gas Flow Rate (litters) : 11 negative value(s), min=-2.533', 'Gas Flow Rate (m3) : 11 negative value(s), min=-0.002533', 'Gas Yield (m3/Kg): 11 negative value(s), min=-0.08426']
  - `04_food_waste_gasification\FWG Gas Flow Rate@700 C.xlsx` [`FWG SR 0.345 15.11.19`] (88x13, miss=31.64%): dup_cols=['GFM Rotation']; empty_cols=2; suspicious_num=['Gas Flow Rate (litters) : 11 negative value(s), min=-2.9', 'Gas Flow Rate (m3) : 11 negative value(s), min=-0.0029', 'Gas Yield (m3/Kg): 11 negative value(s), min=-0.09628']
  - `04_food_waste_gasification\FWG Gas Flow Rate@700 C.xlsx` [`FWG SR 0.4025 16.11.19`] (88x13, miss=31.64%): dup_cols=['GFM Rotation']; empty_cols=2; suspicious_num=['Gas Flow Rate (litters) : 17 negative value(s), min=-3.133', 'Gas Flow Rate (m3) : 17 negative value(s), min=-0.003133', 'Gas Yield (m3/Kg): 17 negative value(s), min=-0.104']
  - `04_food_waste_gasification\FWG Gas Flow Rate@700 C.xlsx` [`FWG SR 0.345R1 6.1.20`] (88x13, miss=36.63%): dup_cols=['GFM Rotation']
  - `04_food_waste_gasification\FWG Gas Flow Rate@700 C.xlsx` [`FWG SR 0.345R2 8.1.20`] (88x13, miss=35.31%): dup_cols=['GFM Rotation']; suspicious_num=['Gas Flow Rate (litters) : 2 negative value(s), min=-0.07', 'Gas Flow Rate (m3) : 2 negative value(s), min=-7e-05', 'Gas Yield (m3/Kg): 2 negative value(s), min=-0.002323']
  - ... (91 additional flagged sheets recorded in JSON report)

## BIO4AFRICA Hydrochar Characterisation (`05_bio4africa_hydrochar_characterisation`)
- **Source**: https://zenodo.org/records/14222952
- **License**: `CC-BY-4.0`
- **Verification Status**: `verified` | **ML-Ready (as-is)**: `False`
- **Process Type(s)**: Hydrothermal Carbonisation (HTC)
- **Provenance**: Hydrochar Characterization.xlsx is 100% primary experimental (IHE Delft B4A batch unit); Machine learning database.xlsx combines IHE experimental + literature-derived HTC records.
- **Checksums**: `{'verified': 2}` | **Tabular Files**: `2` (`9` sheets/tables, `1879` parsed rows, `8` duplicate rows, `140` whitespace-only cells)
- **Observed Units / Yield Bases**: wt% hydrochar mass yield, wt% elemental/proximate, m2/g BET
- **ML Eligibility Assessment**: Not automatically ML-ready without gating: requires whitespace-to-NaN parsing in Yield_h, duplicate/group-leakage audit, and multi-criteria CV evaluation.
- **Dataset-Specific Scientific Flags**:
  - Whitespace-only cells detected in Database (MAIN) Yield_h: 4 cell(s) (must remain NaN, never 0).
  - Inconsistent Feedstock type labels in Database (MAIN): [{'normalized': 'animal manure', 'variants': ['Animal manure', 'Animal manure ']}, {'normalized': 'food waste', 'variants': ['Food waste', 'Food waste ']}].
  - 100% empty columns in Database_linked: ['S_B', 'S_h'].
- **Unresolved Limitations**:
  - Hydrochar Characterization.xlsx contains '-' placeholder strings in Mass yield (%) and '±' uncertainty strings in CO2 (%).
  - Database (MAIN) contains repeated feedstock baseline descriptors across varying T/RT runs and 1 exact duplicate row; grouped CV is required before trusting ML metrics.
- **Flagged Tables/Sheets (7 of 9)**:
  - `05_bio4africa_hydrochar_characterisation\Hydrochar Characterization.xlsx` [`Process parameters, Mass yield,`] (60x8, miss=5.83%): mixed_cols=['Mass yield (%)']
  - `05_bio4africa_hydrochar_characterisation\Hydrochar Characterization.xlsx` [`Inorganics`] (58x27, miss=17.24%): mixed_cols=['Al', 'Mg', 'Ti', 'As', 'Cu']
  - `05_bio4africa_hydrochar_characterisation\Hydrochar Characterization.xlsx` [`Liquid Characterization`] (41x19, miss=23.23%): mixed_cols=['pH']
  - `05_bio4africa_hydrochar_characterisation\Hydrochar Characterization.xlsx` [`Gas Characterization`] (41x6, miss=27.24%): mixed_cols=['Gas Volume (mL)', 'Pressure of Unloading (bar)', 'Temperatue of Unloading (C)']
  - `05_bio4africa_hydrochar_characterisation\Machine learning database.xlsx` [`Database (MAIN)`] (502x24, miss=2.19%): ws_cells=70; inconsistent_text=['Feedstock type: 2 inconsistent label group(s)', 'Raw feedstock: 4 inconsistent label group(s)']
  - `05_bio4africa_hydrochar_characterisation\Machine learning database.xlsx` [`Database_linked`] (502x26, miss=9.71%): ws_cells=70; empty_cols=2; inconsistent_text=['Feedstock type: 2 inconsistent label group(s)', 'Raw biomass: 4 inconsistent label group(s)']
  - `05_bio4africa_hydrochar_characterisation\Machine learning database.xlsx` [`Raw_Dataset `] (606x57, miss=47.12%): dup_cols=['Ash (%)', 'FC+VM+Ash', 'Fixed Carbon (%)', 'H (%)', 'N(%)', 'O(%)', 'O+ C +H+N+Ash.', 'S (%)', 'Volatiles (%)']; mixed_cols=['Unnamed: 8', 'Unnamed: 10', 'C(%)', 'H (%)', 'N(%)']; inconsistent_text=['Unnamed: 2: 3 inconsistent label group(s)', 'Unnamed: 3: 4 inconsistent label group(s)', 'Unnamed: 9: 3 inconsistent label group(s)']
