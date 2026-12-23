# LCMS-OSMAC-A34
A Python application for known metabolite screening, MS/MS spectral inspection, molecular network exploration and OSMAC-based metabolomic analysis.
# LCMS-OSMAC Advanced v2

**A Python application for LC-MS/MS data analysis, known-molecule screening, and OSMAC-based metabolomic exploration.**

## 1. Overview

LCMS-OSMAC Advanced v2 is a Python-based desktop application designed to support the analysis and exploration of LC-MS/MS metabolomic data.

The application was developed to facilitate the screening of known molecules, comparison of metabolite profiles across different culture media, visualization of analytical results, and exploration of MS/MS molecular networks.

The software is intended as a research support tool for the investigation of microbial secondary metabolites, particularly in the context of OSMAC (*One Strain–Many Compounds*) studies.

## 2. Main Features

The application provides the following functionalities:

- **Feature table loading:** Import LC-MS feature tables in CX, CX2, or CSV formats.
- **Batch screening:** Search the feature table against a local database of known molecules.
- **Heatmap visualization:** Visualize the distribution and relative intensities of detected known molecules across culture media.
- **Principal Component Analysis (PCA):** Explore similarities and differences between metabolomic profiles.
- **MS/MS spectra loading:** Import tandem mass spectra in MGF or MSP formats.
- **Molecular network integration:** Load molecular networking edge tables in CSV format and network structures in GraphML format.
- **Interactive molecular exploration:** Select known molecules, inspect their MS/MS spectra, and explore their molecular network neighbours.
- **Excel export:** Export analytical results for further examination.

## 3. Project Structure

The repository should contain the following files:

```text
LCMS-OSMAC-A34/
│
├── LCMS_OSMAC_Advanced_v2.py
├── molecules_known.py
├── requirements.txt
├── README.md
└── .gitignore
```

### File descriptions

- `LCMS_OSMAC_Advanced_v2.py`: Main application source code.
- `molecules_known.py`: Local reference database containing the known-molecule information used by the screening module.
- `requirements.txt`: Python package dependencies.
- `README.md`: Project documentation.
- `.gitignore`: Files and directories excluded from Git tracking.

**Important:** The `molecules_known.py` file is required for the application to run correctly.

## 4. System Requirements

| Component | Requirement |
|---|---|
| Operating system | Windows |
| Python | 3.13.13 |
| Architecture | 64-bit recommended |
| Interface | Tkinter / CustomTkinter |
| Data processing | NumPy, Pandas |
| Visualization | Matplotlib, Seaborn |
| Statistical analysis | Scikit-learn |
| Excel support | OpenPyXL |

## 5. Dependencies

The application uses the following Python packages:

```text
numpy
pandas
matplotlib
seaborn
scikit-learn
customtkinter
openpyxl
```

Install all dependencies using:

```bash
python -m pip install -r requirements.txt
```

## 6. Installation

### Step 1. Install Python

Install Python 3.13.13 (64-bit) and ensure that Python is available from the command line.

Check the installed version:

```bash
python --version
```

### Step 2. Clone the repository

```bash
git clone YOUR_PRIVATE_REPOSITORY_URL
```

Navigate to the project directory:

```bash
cd LCMS-OSMAC-A34
```

### Step 3. Create a virtual environment

```bash
py -3.13 -m venv .venv
```

Activate it:

```bash
.venv\Scripts\activate
```

### Step 4. Install dependencies

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install the required packages:

```bash
python -m pip install -r requirements.txt
```

## 7. Running the Application

Launch the application using:

```bash
python LCMS_OSMAC_Advanced_v2.py
```

The application can also receive a feature table as a command-line argument:

```bash
python LCMS_OSMAC_Advanced_v2.py souches.cx
```

To disable automatic analysis at startup:

```bash
python LCMS_OSMAC_Advanced_v2.py --no-auto-analysis
```

## 8. Supported Input Files

| File format | Purpose |
|---|---|
| CX | LC-MS feature table |
| CX2 | LC-MS feature table |
| CSV | Feature tables and molecular network edge data |
| MGF | MS/MS spectra |
| MSP | MS/MS spectra |
| GraphML | Molecular network structure |

The availability of specific analyses depends on the input files provided.

## 9. Default Analysis Parameters

The application includes predefined parameters that can be modified in the source code.

| Parameter | Default value |
|---|---:|
| Minimum intensity | 1000 |
| Maximum mass tolerance | 5 ppm |
| Retention time tolerance | 0.1 min |
| Peak retention time tolerance | 0.15 min |
| Default strain | A34 |
| Positive ionization mode | Enabled |
| Protonated ion requirement | Enabled |

These parameters should be considered when interpreting the analytical results.

## 10. Scientific Considerations and Limitations

The application is intended for exploratory metabolomic analysis and candidate annotation.

- **Known-molecule screening:** A database match represents a candidate annotation and should not be considered definitive compound identification.
- **Compound identification:** Confirmation requires appropriate analytical evidence, such as accurate mass, retention time, MS/MS fragmentation patterns, and comparison with authentic standards or reliable reference libraries.
- **PCA:** Principal Component Analysis is used for exploratory visualization of metabolomic variation. Statistical conclusions require an appropriate experimental design and independent biological replicates.
- **Molecular networking:** Network neighbours provide structural or spectral context but do not independently confirm molecular identity or biosynthetic relationships.
- **Profile similarity:** Similarity calculations based on metabolite intensity profiles across culture media describe profile-level similarity and should not be confused with MS/MS spectral similarity.
- **Automated exclusions:** Rule-based filtering may remove contaminants or common background compounds, but some biologically relevant features could also be excluded. Results should therefore be reviewed carefully.

## 11. Reproducibility

For reproducible analyses, users should:

1. Use the same version of the application.
2. Record the Python version and installed package versions.
3. Keep the original input files.
4. Document changes to analysis parameters.
5. Use the same local known-molecule database when comparing results.

The `requirements.txt` file provides the package dependencies needed to recreate the software environment.

## 12. Intended Use

This software was developed as a research tool for LC-MS/MS data exploration and OSMAC-based metabolomic investigations.

It is intended to assist researchers in organizing analytical data, screening candidate known molecules, comparing culture conditions, and exploring molecular networking information.

The application does not replace expert validation or confirmatory analytical procedures.

## 13. Contact and Contributions

For questions, technical feedback, or scientific suggestions, please contact the repository maintainer.

Contributions and suggestions for future improvements are welcome.

---

**Project:** LCMS-OSMAC Advanced v2  
**Target organism:** *Streptomyces* sp. A34  
**Programming language:** Python  
**Repository visibility:** Private
