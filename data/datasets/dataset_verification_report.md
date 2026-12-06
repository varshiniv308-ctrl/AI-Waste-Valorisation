# Dataset Verification Report

**Workspace**: `data/datasets/`  
**Verification Date**: 2026-12-05  
**Policy**: Original files and filenames are preserved unmodified. Missing values are retained as `NaN`/blank and never converted to `0`. No datasets, conversion processes, or incompatible yield units have been merged. No ML models have been trained.

---

## 1. Pre-Existing Directory Inspection & Repository Acquisition

- **Initial State of `data/datasets/`**: Contained only `.gitkeep`. Neither Dataset 1 nor Dataset 2 was pre-existing in the workspace.
- **Acquisition Outcome**: All **5 datasets** were downloaded from their official repositories into dedicated subfolders under `data/datasets/` with original filenames preserved. Complete per-file sizes, URLs, and cryptographic hashes are recorded in [dataset_download_manifest.csv](file:///d:/Varshini/AI_Waste_Valorisation/data/datasets/dataset_download_manifest.csv).

---

## 2. Five-Dataset Verification Summary Table

| Dataset Name | Download Status | Files Found | Record Count | Process Type | Potential ML Targets | Verification Status | Key Limitations |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Biomass Hydrothermal Conversion** | Downloaded (`44` files; Git LFS `master_dataset.csv` SHA-256 verified) | `master_dataset.csv` + `7` metadata/ingestion CSVs + `36` docs/notebooks/PDFs/scripts | `3,693` rows × `145` cols (`master_dataset.csv`) | Hydrothermal (`HTL`: 2,166; `HTL_solvothermal`: 994; `HTC`: 524; `APR`: 9) | `Yield_biooil_wt_pct` (`n=2,979`), `Yield_char_wt_pct` (`n=2,637`), `HHV_biooil_MJ_per_kg` (`n=1,352`), `HHV_char_MJ_per_kg` (`n=932`) — *only when stratified by `process_subtype` & single `yield_basis`* | **Verified** (checksum & metadata audited; requires filtering before ML) | 100% literature-derived; **80 distinct `yield_basis` strings**; author pre-imputation in feedstock columns (`HHV_feedstock_imputed`: 3,664/3,693, `hemicellulose_imputed`: 1,286, `cellulose_imputed`: 1,247, `Lignin_imputed`: 254); `LCH_closure_flag` >105% on 89 rows; `27.29%` overall missingness; `Carbon_yield_*` stored as fractions (`0.001–0.75`) |
| **2. Food Waste Hydrothermal Conversion** | Downloaded (`7/7` files MD5 verified) | `HTLYieldData - Publi.xlsx` (`2` sheets), `Supp.docx`, `5` `.7z` archives (`GCMS`, `GPC`, `µGC-Batch`, `µGC-Cont`, `Code`) | `243` rows × `22` cols (`Resume`); `6` recycle runs (`Recycle`) | Hydrothermal Liquefaction (`HTL` batch & continuous) | `Oil` (`n=243`), `Biocrude` (`n=151`), `Char` (`n=150`) — *currently blocked pending unit/method resolution* | **Partially Verified** (MD5 valid; unresolved measurement definitions) | Mixed origin (`60` primary `This work` + `183` literature); **missing unit headers** in `Resume` vs decimal fractions (`0.0682–0.4723`) labeled `%w` in `Recycle`; dry vs daf basis unspecified; undocumented numeric `Method` (`1` vs `2`); mass-balance sum `Biocrude+Gas+WaterPhase` spans `87.45–115.32`; GC-MS uncalibrated (`area %` only); `.7z` archives require external 7-Zip extraction |
| **3. Food Waste Fermentation** | Downloaded (`1` workbook; no repository checksum published) | `Dataset_De Groof 2020_...xlsx` (`11` sheets) | `3` operating regimes (`HH/LO`, `LH/LO`, `LH/HO`) in duplicate; `133` monitoring rows across `HHLO`/`LHLO`/`LHHO`; `66` kinetic rows; `470` OTUs | Anaerobic Food Waste Fermentation / Chain Elongation (SBR) | None suitable for generalizable supervised ML (`ml_ready = False`) | **Verified (Not ML-Ready)** | **Only 3 independent operating conditions** (duplicate reactors = pseudoreplicated time series); unsuitable for tabular ML generalization; no checksum published on Bath archive (`no_published_checksum`); wide multi-header summary sheets |
| **4. Food Waste Gasification** | Downloaded (`8/8` workbooks SHA-256 verified) | `8` `.xlsx` workbooks (`78` sheets total across `700 °C` and `800 °C`) | `~15` summary columns (`700 °C`) & `6` runs (`800 °C`); `24–29` run sheets at `700 °C`, `6` at `800 °C` | Steam Gasification of Food Waste (`700 °C`, `800 °C`) | None suitable for multi-feedstock ML (`ml_ready = False`) | **Verified with Anomalies (Not ML-Ready)** | **`CC BY NC 3.0` Non-Commercial license**; single feedstock batch (no feedstock variance), only 2 temperatures; raw anomalies preserved (`-257.38 g` dilute liquid / `-856.9%` water in `800 °C SR0.5`; `130.13 g` vs `30.13 g` sample weight discrepancy across `700 °C` sheets); fragmented multi-table layouts |
| **5. BIO4AFRICA Hydrochar Characterisation** | Downloaded (`2/2` workbooks MD5 verified) | `Hydrochar Characterization.xlsx` (`5` sheets), `Machine learning database.xlsx` (`4` sheets) | `60` experimental HTC runs (`Hydrochar Char.`); `502` rows × `24` cols (`Database (MAIN)`) | Hydrothermal Carbonisation (`HTC`) | `Yield_h` (`n=498` numeric), `C_h`/`H_h`/`N_h`/`O_h`/`Ash_h` (`n=502`), `VM_h`/`FC_h` (`n=478`) in `Machine learning database.xlsx`; `Mass yield (%)` (`n=46`) & `BET Surface area` (`n=52`) in `Hydrochar Char.` | **Verified (Minor Hygiene Warnings)** | `Machine learning database.xlsx` combines IHE experimental + literature runs (`464` unique feedstock-condition tuples, `1` exact duplicate row, trailing-space class labels `'Food waste '` vs `'Food waste'`); **`4` cells in `Yield_h` contain `'  '` whitespace**; `S_B`/`S_h` 100% empty in `Database_linked`; `Hydrochar Characterization.xlsx` contains `'-'` dashes & `'±'` strings |

---

## 3. Detailed Per-Dataset Inspection

### Dataset 1: Biomass Hydrothermal Conversion
- **Folder**: `data/datasets/01_biomass_hydrothermal_conversion/`
- **Official Source**: <https://github.com/transforming-chemistry/BiomassLignocellulose-HTL-HTT-HTC-Conversion-Data> (DOIs referenced in repo: `10.22000/8bnbhqccf4aq7kea` in `README.md`, `10.22000/0b7ffmw1jtca3gw3` in `LICENSE`)
- **License**: `CC-BY-4.0`
- **Checksum Verification**: `master_dataset.csv` (`6,196,175` bytes) passed exact **SHA-256** verification against its Git LFS pointer (`dd008bb0344be4278b02c25988eb74ec3319a13c3d00b677ecb5f260dd9919e6`). The remaining 43 files (metadata, documentation, notebooks, sample ingestion CSVs/PDFs, helper Python modules) were extracted from the official `main` archive (no per-file checksums published).
- **Files Inspected**:
  - `master_dataset.csv`: **3,693 rows × 145 columns**, overall missingness **27.29%** (`146,139 / 535,485` cells).
  - `metadata/column_metadata.csv`: **145 rows × 6 columns** (`12.18%` missing).
  - `notebooks/Samples_ingestion_notebooks/CSVs/` (6 sample extraction CSVs, 5–28 rows each; e.g., `Hita_2018_KraftLignin_NobleMetalCats.csv` 8 rows are represented in `master_dataset.csv`).
- **Record Origin**: **100% literature-derived** from peer-reviewed publications spanning **1982–2026** (`186` unique DOIs, `188` unique `paper_title` values, `419` unique `Provenance` descriptions).
- **Features, Targets, Units & Yield Bases**:
  - **Feedstock features**: Elemental `C/H/O/N/S/Ash_feed_wt_pct` (`wt%`), polymeric `Lignin/Cellulose/Hemicellulose/Extractives_feed_wt_pct` (`wt%`), molar `O_C_feed_molar`, `H_C_feed_molar`, `HHV_feed_MJ_per_kg` (`MJ/kg`), `Moisture_min/max_wt_pct_ar` (`98.0%` missing).
  - **Process features**: `process_type` (`Hydrothermal`: 3,693), `process_subtype` (`HTL`: 2,166; `HTL_solvothermal`: 994; `HTC`: 524; `APR`: 9), `T_reaction_C` (`°C`, `0.03%` missing), `t_residence_min` (`min`, `0.35%` missing), `solvent_or_medium`, `IC_feed_wt_pct_slurry`, `pressure_reaction_MPa` (string-typed to retain `"autogenous"`), `catalyst` (`2,121` `"none"`; `82` rows contain nano-like catalysts such as `Fe/CNSs (iron on carbon nanospheres)`, `Fe3O4`, `NiMo/Al2O3`, `Co/TiO2`).
  - **Target variables & missingness**:
    - `Yield_biooil_wt_pct` (`wt%`): `2,979` non-null (`19.33%` missing; `0.0–100.0`)
    - `Yield_char_wt_pct` (`wt%`): `2,637` non-null (`28.59%` missing; `0.10–98.0`)
    - `Yield_gas_wt_pct` (`wt%`): `1,135` non-null (`69.27%` missing; `0.0–86.43`)
    - `Yield_aqueous_wt_pct` (`wt%`): `964` non-null (`73.90%` missing; `0.0–80.82`)
    - `Yield_gas_water_wt_pct` (`wt%`): `534` non-null (`85.54%` missing; `0.0–77.5`)
    - `HHV_biooil_MJ_per_kg` (`MJ/kg`): `1,352` non-null (`63.39%` missing; `4.35–43.7`)
    - `HHV_char_MJ_per_kg` (`MJ/kg`): `932` non-null (`74.76%` missing; `0.58–46.6`)
    - `Energy_yield_biooil_pct` (`%`): `1,173` non-null (`68.24%` missing; `0.09–34.45`)
    - `Carbon_yield_biooil_pct` (fractional `0.001–0.75` despite `_pct` suffix!): `1,196` non-null (`67.61%` missing)
  - **Yield Basis Heterogeneity**: `80` unique strings in `yield_basis` (e.g., `wt% of dry feedstock`: 1,787; `wt% of dry, ash-free feedstock`: 255; `wt% of dry feed`: 117; `wt% of dry biomass feed`: 114; `wt% of dry biomass`: 106; `wt% of daf feedstock`: 69).
- **ML Target Suitability & Limitations**:
  - `Yield_biooil_wt_pct` (`HTL` / `HTL_solvothermal`) and `Yield_char_wt_pct` (`HTC` / `HTL`) are viable ML targets **only when filtered to a single `process_subtype` and a compatible `yield_basis`**.
  - **Crucial Limitation**: Upstream authors pre-imputed several feedstock columns (`HHV_feedstock_imputed`: `3,664/3,693`, `hemicellulose_imputed`: `1,286`, `cellulose_imputed`: `1,247`, `Lignin_imputed`: `254`, `N_imputed`: `142`, `Ash_imputed`: `11`), and `89` rows fail strict lignocellulosic closure (`LCH>105` / `LCH>110`). Any ML pipeline must evaluate sensitivity with and without author-imputed rows.

---

### Dataset 2: Food Waste Hydrothermal Conversion
- **Folder**: `data/datasets/02_food_waste_hydrothermal_conversion/`
- **Official Source**: <https://zenodo.org/records/6940211> (DOI: `10.5281/zenodo.6940211`)
- **License**: `CC-BY-4.0`
- **Checksum Verification**: All `7` files (`HTLYieldData - Publi.xlsx`, `Supp.docx`, `GCMS.7z`, `GPC.7z`, `µGC-Batch.7z`, `µGC-Cont.7z`, `Code.7z`) verified against Zenodo **MD5** checksums (`7/7` verified).
- **Workbook Sheets Inspected (`HTLYieldData - Publi.xlsx`)**:
  - `Resume`: **243 rows × 22 columns**, `11.82%` overall missingness (`Biocrude`: 92 missing / `37.86%`; `Char`: 93 missing / `38.27%`; `Gas`: 132 missing / `54.32%`; `WaterPhase`: 132 missing / `54.32%`; `Experiment No`: 183 missing / `75.31%`).
  - `Recycle`: **9 rows after title / 6 experimental aqueous-recycle rows (`W2R-22` to `W2R 27`) × 9 columns** (`24.69%` missingness including layout rows).
- **Record Origin**: **Mixed** — `Resume` contains **60 primary experimental rows** (`Ref == "This work"`, Haarlemmer `54` + Roubaud `6`) and **183 literature-derived rows** across `12` external DOIs/citations (`205` `FW` food waste + `38` `Pure` model compounds). `Recycle` contains **6 primary experimental runs**.
- **Unresolved Measurement Definitions & Limitations (`partially_verified`)**:
  1. **Missing units & contradictory scales**: `Resume` lacks unit headers (`Oil` `2.0–78.0`, `Biocrude` `22.41–86.48`, `Temperature` `200–400`, `Polarity` `0.009–0.654`), whereas `Recycle` uses `Yield Biocrude %w`, `Yield oil %w`, `yield char %w`, `gas yield %w` with **decimal fractions** (`0.0682–0.4723`) instead of percentages (`0–100`).
  2. **Ambiguous yield basis & phase definitions**: Dry vs. dry-ash-free basis is not declared in the spreadsheet. `Method` is coded `1` (`83` rows, including all `60` `"This work"` runs) or `2` (`160` rows, all literature) without an inline legend in the workbook. When `Biocrude` is reported, `Biocrude + Gas + WaterPhase` spans `87.45–115.32`, and `Biocrude - Oil - Char` differs by up to `15.32`.
  3. **Duplicate rows**: `2` exact duplicate rows in `Resume` (plus repeated `Experiment No` entries representing sub-analytical replicates like `W2R-B71` with differing `Oil`/`Char` values).
  4. **GC-MS limitation (`Supp.docx`)**: Explicitly states *"Calibration for quantification was not performed. Area percentage are provided for information."*
  5. **Archives**: `5` `.7z` archives (`GCMS.7z`, `GPC.7z`, `µGC-Batch.7z`, `µGC-Cont.7z`, `Code.7z`) are intact and MD5-verified, but unextracted (`7z` CLI unavailable in environment).
- **ML Suitability**: `Oil` (`n=243`) and `Biocrude` (`n=151`) should **not** be used for automated ML training until units, `Method` (`1` vs `2`), replicate structure, and dry/daf bases are verified against `Code.7z` / the primary publication.

---

### Dataset 3: Food Waste Fermentation
- **Folder**: `data/datasets/03_food_waste_fermentation/`
- **Official Source**: <https://researchdata.bath.ac.uk/946/> (DOI: `10.15125/BATH-00946`)
- **License**: `CC-BY-4.0`
- **Checksum Verification**: `Dataset_De Groof 2020_Selecting fermentation products for food waste valorisation with HRT and OLR as the key operational parameters.xlsx` (`816,594` bytes) downloaded intact. University of Bath EPrints/METS metadata published **no checksum** (`no_published_checksum`); computed MD5 and SHA-256 are logged in `dataset_download_manifest.csv`.
- **Workbook Sheets Inspected (all 11 sheets)**:
  - `Read me`: `53 × 22` parsed (`75.56%` sparse layout); defines acronyms, stoichiometry, MW, and COD conversion constants.
  - `Feedstock`: `27 × 72` (`86.88%` sparse); characterizes `FW 1`, `FW 2 × 0.62 dilution`, and `FW 2` (`pH`, `conductivity`, `solids`, `COD`, `carbohydrates`, `proteins`, `lipids`).
  - `Operation`: `5 × 20` (`32.0%` missing); summary `OLR` (`gCOD/L/d`) and `HRT` (`days`) for 3 regimes (`HH/LO`, `LH/LO`, `LH/HO`).
  - `Outcome`: `69 × 21` (`49.0%` missing); steady-state concentrations (`gCOD/L`), selectivity (`% gCOD/gCOD_CA`), and net production rates (`gCOD/L/d`) for `Lactic acid`, `Ethanol`, `C1`–`C8` acids, `VFAs (C1-C4)`, and `MCCAs (C5-C8)`.
  - `HHLO` (`49 × 130` after header, `16.46%` missing), `LHLO` (`41 × 130`, `21.39%` missing), `LHHO` (`43 × 130`, `16.75%` missing): time-series duplicate-reactor cycle logs (`Time (day)`, `HRT`, `OLR`, `pH`, VFA/alcohol concentrations).
  - `Kinetics - LHLO` (`26 × 18`, `5.98%` missing), `Kinetics - HHLO` (`10 × 21`, `18.10%` missing), `Kinetics - LHHO` (`30 × 21`, `16.98%` missing): intra-cycle kinetic profiles (`Time (hours) - after feed`, `pH`, `Glucose`, `Lactic acid`, `Ethanol`, `C1`–`C8` in `gCOD/L`).
  - `OTU_table`: `470 × 46` (`28.69%` missing): 16S rRNA V4 relative abundance (`%`) across inoculum and reactor samples.
- **Record Origin**: **100% primary experimental** lab-scale sequencing batch reactor (SBR) experiments (De Groof et al., *Waste Management*, 2020).
- **ML Suitability & Limitations**:
  - **Unsuitable for supervised ML** (`ml_ready = False`). Despite 133 reactor monitoring rows and 66 kinetic samples, there are only **3 distinct operational conditions** (`HH/LO`, `LH/LO`, `LH/HO`) across duplicate reactors; treating autocorrelated cycle measurements as independent observations would leak regime identity and overfit. Best suited for **experimental regime comparison, kinetic visualization, and literature-linked process analysis**.

---

### Dataset 4: Food Waste Gasification
- **Folder**: `data/datasets/04_food_waste_gasification/`
- **Official Source**: <https://data.mendeley.com/datasets/ht2tmjxvf9/1> (DOI: `10.17632/ht2tmjxvf9.1`; linked article DOI `10.1016/j.ijhydene.2020.05.168`)
- **License**: **`CC BY NC 3.0`** (**Non-Commercial use only**).
- **Checksum Verification**: All `8` `.xlsx` workbooks (`78` sheets total) passed **SHA-256** verification against Mendeley Data API hashes (`8/8` verified).
- **Workbooks & Sheets Inspected**:
  - `FWG Gas Flow Rate@700 C.xlsx` (`25` sheets: `24` per-run sheets + `Combined Gas Yield`)
  - `FWG Gas Flow Rate@800 C.xlsx` (`7` sheets: `6` per-run sheets + `Comparision`)
  - `FWG Material Balance and Temperature Profile @700 C.xlsx` (`28` sheets: `Print` template + `26` per-run sheets + `Combined Char Tar Gas Yield`)
  - `FWG Material Balance and Temperature Profile @800 C.xlsx` (`3` sheets: `3` per-run sheets)
  - `Gas Composition Graphs@700 C.xlsx` (`29` sheets: `29` per-run GC sheets, including `FWP` pyrolysis and `< 8` mesh runs)
  - `Gas Composition Graphs @800 C.xlsx` (`6` sheets: `6` per-run GC sheets)
  - `Results@700 C.xlsx` (`6` sheets: `Syn Gas Flow Rate`, `Gas Composition`, `Hydrogen Flow Rate`, `Syn Gas Yield-Tar-Solid Residue`, `ATE`, `Graphs` [empty `0×0`])
  - `Results @800 C.xlsx` (`9` sheets: `_xltb_storage_`, `Syn Gas Flow Rate`, `Gas Composition`, `Hydrogen Flow Rate`, `Syn Gas Yield-Tar-Solid Residue`, `Hydrogen Yield`, `ATE`, `Properties`, `Graphs` [empty `0×0`])
- **Record Origin**: **100% primary experimental** steam gasification of kitchen food waste (`BSS 8–10` mesh; fixed proximate properties: Moisture `11.312%`, Ash `3.304% db`, VM `73.262% db`, FC `12.122% db`, HHV `15.682 MJ/kg`).
- **Targets & Units**: `Gas Yield (m3/Kg)`, `Hydrogen Yield (m3/Kg)`, `Char (%)`, `Tar (%)`, `HHV` / `LHV (MJ/Nm3)`, gas composition (`CO2`, `H2`, `CH4`, `CO`, `O2`, `N2` in `%`, reported both raw and $\text{O}_2/\text{N}_2$-free).
- **ML Suitability & Unresolved Anomalies**:
  - **Unsuitable for predictive ML** (`ml_ready = False`): only `6` steam-rate conditions at `800 °C` and `~9–15` summary runs across `700 °C`, with **zero feedstock composition variation** and only `2` temperatures.
  - **Observed raw workbook anomalies (unmodified)**:
    - In `FWG Material Balance and Temperature Profile @800 C.xlsx` (`FWG8-10 SR0.5 (30) 17.3.20`), `Weight of Dluite Liquid = -257.379 gm` and `Weight of Water = -258.194 gm (-856.90%)`.
    - Cross-workbook weight discrepancy: `FWG SR 0.125 22.1.20` records `130.134 gm` biomass weight in `FWG Gas Flow Rate@700 C.xlsx` (`0.0817 m3/kg`) vs. `30.134 gm` in `FWG Material Balance... @700 C.xlsx`; similarly `FWG SR0.75 14.1.20` records `130.133 gm` in Material Balance vs. `30.133 gm` in Gas Flow Rate (`0.946 m3/kg`).
    - Multi-block Excel sheets contain trailing `1000`-row blank grids, mixed date formats, and non-tabular `Graphs` / `_xltb_storage_` tabs.

---

### Dataset 5: BIO4AFRICA Hydrochar Characterisation
- **Folder**: `data/datasets/05_bio4africa_hydrochar_characterisation/`
- **Official Source**: <https://zenodo.org/records/14222952> (DOI: `10.5281/zenodo.14222952`)
- **License**: `CC-BY-4.0`
- **Checksum Verification**: Both `.xlsx` files passed Zenodo **MD5** verification (`2/2` verified).
- **Workbooks & Sheets Inspected**:
  1. `Hydrochar Characterization.xlsx` (**5 sheets**, **100% primary experimental** IHE Delft HTC batch unit, `B4A-*` samples):
     - `Process parameters, Mass yield,` (`60` sample rows × `9` cols; `Temperature (°C)`, `Residence time (h)`, `Biomass loading (%)`, `Stirring rate (rpm)`, `Mass yield (%)` [`46` numeric, `12` `NaN`, `2` `'-'`], `BET Surface area (m2/g)` [`52` numeric, `0.659–11.329 m²/g`]).
     - `Proximate analysis, CHNS, HHV` (`49` sample rows × `14` cols; `Ash`, `Volatile solids (%)`, `Volatile matter (%)`, `Fixed carbon (%)`, `C/H/N/S/O/Cl (%)`, `HHV (MJ/Kg)`, `LHV (MJ/Kg)`).
     - `Inorganics` (`58` sample rows × `28` cols; `22` trace/macro elements in `mg/Kg`).
     - `Liquid Characterization` (`41` sample rows × `20` cols; `pH`, `DOC (mg/L)`, `TDN (mg/L)`, `13` elements in `mg/L`).
     - `Gas Characterization` (`41` sample rows × `7` cols; `Gas Volume (mL)`, `Pressure (bar)`, `Temperature (C)`, `CO2 (%)` formatted as `'30.2±0.21'` strings, `CH4 (%)`).
  2. `Machine learning database.xlsx` (**4 sheets**, **combined IHE experimental + literature-derived** HTC data):
     - `Database (MAIN)`: **502 rows × 24 cols**, overall missingness **2.19%** (`WV`: 50 missing; `VM_B`, `FC_B`, `VM_h`, `FC_h`: 24 missing each; `ST`: 118 missing). Features: `Feedstock type`, `Raw feedstock`, `RV` (reactor volume mL), `WV` (water volume mL), `M` (moisture wt%), `C_B/H_B/N_B/O_B`, `VM_B/FC_B/Ash_B`, `BW` (biomass-to-water ratio), `T` (`120–370 °C`), `RT` (`0–1440 min`), `ST` (`0–500 rpm`). Outputs: `C_h`, `H_h`, `N_h`, `O_h`, `VM_h`, `FC_h`, `Ash_h`, `Yield_h` (`17.4–94.15%`).
     - `Database_linked`: **502 rows × 26 cols**, `9.71%` missingness (adds `S_B` and `S_h`, both **100% empty** `0/502`).
     - `Graphs`: `26 × 31` outlier summary sheet (`84.62%` sparse).
     - `Raw_Dataset `: `680 × 68` (`60.37%` missingness; `530` rows with `Feedstock type`, `40` source descriptions).
- **ML Suitability & Limitations**:
  - `Database (MAIN)` is **ML-candidate** for `Yield_h` (`n=498` numeric) and hydrochar composition (`C_h`, `H_h`, `N_h`, `O_h`, `Ash_h`, `n=502`), provided the parser explicitly catches:
    - **`4` cells in `Yield_h` containing whitespace `'  '`** (must map to `NaN`, never `0`).
    - **`1` exact duplicate row** and **grouped feedstock replication** (`464` unique `(Feedstock type, Raw feedstock, T, RT, BW)` tuples; grouped CV by feedstock/study should be checked alongside standard CV to avoid overoptimistic metrics).
    - **Inconsistent category strings** (`'Food waste '` vs `'Food waste'`, `'Animal manure '` vs `'Animal manure'`, `'Agricultural residues '`).
  - `Hydrochar Characterization.xlsx` (`n=46` numeric `Mass yield (%)`, `n=52` `BET Surface area (m2/g)`) has mixed `'-'` and `'±'` strings and small $n$ relative to multi-sheet variables; any ML attempt on it must pass strict multi-criteria gating.
