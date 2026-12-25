# =====================================================
# APPLICATION LC-MS OSMAC AVANCÉE v2
# Compatible : CX / CX2 / CSV / GNPS / SIRIUS
# Interface : CustomTkinter
# ✅ Liste noire contaminants (plastifiants, solvants, milieux, ubiquitaires)
# ✅ Filtre Δmz pour cosinus (évite faux positifs)
# ✅ Export molécules validées → Heatmap + ACP dédiées
# =====================================================

import re
import json
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
import customtkinter as ctk
from tkinter import filedialog
#from  known_molecules_actinomycetes import KNOWN_MOLECULES
from  known_molecules_Firmicutes import KNOWN_MOLECULES

# =====================================================
# LISTE NOIRE CONTAMINANTS — globale
# =====================================================

# =====================================================
# CORRECTIONS (v2) : règle MSI unique + tolérance 5 ppm
# =====================================================
PPM_MAX = 5.0            # tolérance de masse maximale (ppm) pour toute annotation
RT_TOL = 0.1             # min : écart de RT toléré avec le standard (niveau 1)
RT_PEAK_TOL = 0.15       # min : deux features à moins de 0,15 min = même pic
REQUIRE_PROTONATED = True
POSITIVE_ONLY = True     # données ESI+ : les adduits négatifs sont ignorés
PROTON_ADDUCTS = {"[M+H]+", "[M+2H]2+", "[M+3H]3+", "[M+H-H2O]+"}
FIGURE_LEVELS = {1, 2, 3}    # niveaux gardés dans les figures "molécules connues"

# Alias : {"nom (ou début de nom) dans l'annotation CX": "nom dans KNOWN_MOLECULES"}
BL_ALIASES = {
    "deferoxamine": "Desferrioxamine B",
    "deferrioxamine E": "Desferrioxamine E",
    "nocardamine": "Desferrioxamine E",
    "cyclo(L-Phe-D-Pro)": "cyclo(Phe-Pro)",
}

# Niveau 3 : décision MANUELLE (réseau moléculaire / fragments diagnostiques).
# Clé = fragment du nom dans KNOWN_MOLECULES. A VERIFIER avant usage.
MSI3_MANUAL = {
    "desferrioxamine d1": "Réseau : voisin direct de la desferrioxamine E",
    "germicidin a": "Fragments diagnostiques (perte 29,04 Da ; ion m/z 83,013)",
    "germicidin b": "Fragments diagnostiques (perte 29,04 Da ; ion m/z 83,013)",
    "surugapyrone a": "Fragments diagnostiques (perte 15,02 Da ; ion m/z 83,013)",
    # "desferrioxamine g1": "Réseau : à confirmer",
    # "desferrioxamine e-fe": "Réseau : à confirmer",
}


def _norm_name(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def _clean_ann(s):
    return re.sub(r"\[[^\]]*\]", "", str(s))      # retire [CCS=...] etc.


def _same_compound(ann, mol_name):
    """True si l'annotation CX désigne bien la molécule cherchée."""
    a, b = _norm_name(_clean_ann(ann)), _norm_name(_clean_ann(mol_name))
    if not a or not b:
        return False
    if a in b or b in a:
        return True
    for k, v in BL_ALIASES.items():
        nk, nv = _norm_name(k), _norm_name(v)
        if nk and nk in a and (nv in b or b in nv):
            return True
    return False


CONTAMINANTS_BLACKLIST = {

    # ─── PLASTIFIANTS ────────────────────────────────
    "plastifiants": [
        # Phtalates
        "dibutyl phthalate", "di-n-butyl phthalate", "dbp",
        "diethyl phthalate", "dep",
        "dimethyl phthalate", "dmp",
        "dioctyl phthalate", "dop",
        "bis(2-ethylhexyl) phthalate", "dehp", "di(2-ethylhexyl) phthalate",
        "diisobutyl phthalate", "dibp",
        "benzyl butyl phthalate", "bbp",
        "dicyclohexyl phthalate", "dchp",
        "diisononyl phthalate", "dinp",
        "diisodecyl phthalate", "didp",
        "phthalate", "phthalic acid",
        # Antioxydants plastiques
        "bht", "butylated hydroxytoluene", "2,6-di-tert-butyl-4-methylphenol",
        "irganox", "irganox 1010", "irganox 1076",
        "bha", "butylated hydroxyanisole",
        # Autres plastifiants
        "tributyl phosphate", "tbp",
        "triphenyl phosphate", "tpp",
        "triethyl phosphate", "tep",
        "tris(2-chloroethyl) phosphate",
        "polypropylene glycol", "polyethylene glycol",
        "siloxane", "dimethylsiloxane", "cyclopentasiloxane",
        "decamethylcyclopentasiloxane", "d5",
        "dodecamethylcyclohexasiloxane", "d6",
        "octamethylcyclotetrasiloxane", "d4",
        # Acrilates (comme dans votre résultat)
        "prop-2-enoyloxy", "acrylate", "methacrylate",
        "prop-2-enoate", "propenoate",
        "carbamoyloxymethyl", "isocyanate polymer",
    ],

    # ─── CONTAMINANTS SOLVANTS LC-MS ─────────────────
    "solvants": [
        # Adducts méthanol
        "methanol", "meoh", "ch3oh",
        "methyl formate", "dimethyl carbonate",
        # Adducts acétonitrile
        "acetonitrile", "acn", "ch3cn",
        "acetamide",
        # Adducts eau
        "water cluster", "h2o adduct",
        # Acide formique / acétique (modificateurs mobiles)
        "formic acid", "acetic acid",
        # TFA
        "trifluoroacetic acid", "tfa",
        "trifluoroacetyl", "trifluoro",
        # DMSO
        "dimethyl sulfoxide", "dmso",
        # Autres solvants
        "acetone", "isopropanol", "ipa",
        "ethanol", "ethyl acetate",
        "hexane", "heptane",
        # Lock mass / calibrants communs
        "leucine enkephalin", "polyalanine",
        "sodium formate cluster", "sodium acetate cluster",
    ],

    # ─── CONTAMINANTS MILIEUX DE CULTURE ─────────────
    # Spécifique à vos milieux : GPHF / GSB / ISP2 / MYM / SM
    "milieux_culture": [

        # ISOFLAVONES SOJA (milieux GSB et SM : soya meal)
        # Ces composés proviennent du soya meal, pas de la souche
        "glycitein", "glycitin", "malonylglycitin",
        "daidzein", "daidzin", "malonyldaidzin",
        "genistein", "genistin", "malonylgenistin",
        "formononetin", "biochanin a", "biochanin-a",
        "ononin", "sissotrin", "prunetin", "calycosin",
        "4\'7-dihydroxy-6-methoxyisoflavone",
        "7,4-dihydroxy-6-methoxyisoflavone",
        "soyasaponin", "soyasaponin i", "soyasaponin ii",
        "soyasapogenol",
        "coumestrol",

        # PHENOLIQUES SOJA (GSB / SM)
        "chlorogenic acid", "5-caffeoylquinic acid",
        "caffeic acid", "ferulic acid", "p-coumaric acid",
        "syringic acid", "vanillic acid", "gallic acid",
        "myricetin", "hesperidin",

        # COMPOSES EXTRAIT DE MALT (ISP2 / MYM)
        "catechin", "epicatechin", "epicatechin gallate",
        "epigallocatechin", "gallocatechin",
        "coumarin", "melanoidin", "maltol", "isomaltol",
        "maltotriose", "maltotetraose", "maltopentaose", "isomaltose",

        # COMPOSES EXTRAIT DE LEVURE (ISP2 / MYM / GPHF)
        "ergosterol", "zymosterol", "lanosterol", "fecosterol",
        "trehalose", "glutathione",
        "s-adenosyl methionine", "adenosine monophosphate",
        "adenosine diphosphate", "adenosine triphosphate",
        "inosine", "hypoxanthine", "xanthine",
        "uridine", "cytidine", "thymidine",
        "nicotinamide adenine dinucleotide",
        "flavin adenine dinucleotide", "flavin mononucleotide",
        "coenzyme a",

        # PEPTIDES MILIEUX (GPHF / GSB / ISP2)
        "tryptone", "peptone", "casein",
        "tryptophan peptide", "phenylalanine peptide",
        "yeast extract component", "beef extract component",
        "ac-pro-phe", "ac-ile-thr", "h-leu-ser-leu-asp", "ac-val",
        "ala-pro", "pro-ala", "gly-pro", "pro-gly",
        "leu-ala", "ala-leu", "val-leu", "leu-val",
        "phe-ala", "ala-phe",

        # SUCRES (tous milieux)
        "maltose", "maltotriose", "maltotetraose",
        "mannitol", "sorbitol", "fructose", "sucrose",

        # SELS / MINERAUX
        "calcium chloride adduct", "sodium carbonate adduct",

        # AUTRES
        "agar", "agarose", "carrageenan",
        "ampicillin", "kanamycin",
        "isopropyl myristate", "isopropyl miristate",
        "isopropyl myristat",
    ],

    # ─── MOLÉCULES UBIQUITAIRES (non spécifiques) ────
    "ubiquitaires": [
        # Acides aminés libres
        "alanine", "glycine", "valine", "leucine", "isoleucine",
        "proline", "phenylalanine", "tryptophan", "methionine",
        "serine", "threonine", "cysteine", "tyrosine",
        "asparagine", "glutamine", "aspartic acid", "glutamic acid",
        "lysine", "arginine", "histidine",
        # Dipeptides courants ubiquitaires
        "gly-gly", "ala-gly", "gly-ala",
        # Acides gras très communs
        "palmitic acid", "hexadecanoic acid",
        "stearic acid", "octadecanoic acid",
        "oleic acid", "linoleic acid", "linolenic acid",
        "myristic acid", "lauric acid",
        # Lipides courants
        "lysophosphatidylcholine", "lysophosphatidylethanolamine",
        "phosphatidylcholine", "phosphatidylethanolamine",
        # Nucléotides / bases
        "adenine", "guanine", "cytosine", "uracil", "thymine",
        "adenosine", "guanosine",
        # Vitamines ubiquitaires
        "riboflavin", "vitamin b2", "niacinamide", "nicotinamide",
        "pantothenic acid", "vitamin b5",
        "pyridoxine", "vitamin b6",
        "thiamine", "vitamin b1",
        # Métabolites primaires
        "glucose", "fructose", "sucrose",
        "pyruvate", "pyruvic acid",
        "citric acid", "citrate",
        "malic acid", "malate",
        "fumaric acid", "fumarate",
        "succinic acid", "succinate",
        "lactic acid", "lactate",
        "oxalic acid", "oxalate",
        # Acides organiques simples
        "acetic acid", "propionic acid", "butyric acid",
    ],
}

# Liste plate pour recherche rapide (tout en minuscules)
# ✅ Molécules à exclure des figures finales (Heatmap/ACP "connues (batch)")
# suite à la vérification manuelle : l'annotation CX trouvée à cette masse est
# incohérente avec la molécule recherchée (coïncidence de masse - cf. tableau
# de classification). Ajoutez ou retirez des noms ici librement ; le nom doit
# correspondre exactement à la colonne "mol" du batch (voir log de la recherche BATCH).
# ✅ Molécules à exclure des figures finales (Heatmap/ACP "connues (batch)"),
# PAR SOUCHE - une molécule légitime pour une souche peut être une contamination
# croisée pour une autre, donc l'exclusion ne doit jamais être globale.
# La clé "ALL" s'applique quelle que soit la souche sélectionnée (menu déroulant
# "Souche" -> self.selected_strain). Ajoutez/retirez des noms ici librement.
EXCLUDED_FROM_FIGURES_BY_STRAIN = {
    "ALL": [
        "cyclo(Trp-Pro)",                    # annotation CX = S-Metolachlor (herbicide, sans rapport)
        "SCB1 (GBL S. coelicolor)",          # structure SIRIUS sans rapport avec un GBL
    ],
    "A34": [
        "Indole-3-acetic acid (IAA)",        # annotation CX = Vatalanib (médicament, sans rapport) - specifique A34
        # Métabolites typiques de Bacillus/Firmicutes, sans plausibilité biologique
        # pour cette souche Streptomyces - contamination croisée présumée avec B40.
        "Fengycine A", "Bacillomycine D", "Bacillibactine", "Amicoumacine A",
        "Difficidine", "Surfactine A", "Zwittermicine A", "Bacilysine",
    ],
    "B40": [
        # Métabolites typiques des actinomycètes/Streptomyces, sans plausibilité
        # biologique pour cette souche Bacillus - contamination croisée présumée.
        "Desferrioxamine B", "Desferrioxamine D1", "Desferrioxamine E (nocardamine)",
        "Desferrioxamine E-Fe", "Desferrioxamine G1", "Desferridanoxamine", "Coelichelin",
        "Actinorhodine (monomere)", "Germicidin A", "Germicidin B", "Candicidin D",
        "Rimocidin", "Staurosporine", "Epothilone A", "Myriocin (ISP-1)", "Validamycine A",
        "CDA1a (Calcium-Dependent Antibiotic)", "CDA2a", "Phenazine-1-carboxylate",
        "Streptophenazine A", "Streptophenazine O", "Cepafungin I", "Leupeptine",
        "Elastatinal", "Surugamide A", "Surugamide B",
    ],
}

def get_excluded_for_strain(strain_name: str):
    """Retourne la liste d'exclusion applicable : celle de la souche + la liste commune 'ALL'."""
    return (EXCLUDED_FROM_FIGURES_BY_STRAIN.get("ALL", [])
            + EXCLUDED_FROM_FIGURES_BY_STRAIN.get(strain_name, []))

ALL_CONTAMINANTS = []
for category, names in CONTAMINANTS_BLACKLIST.items():
    ALL_CONTAMINANTS.extend([n.lower() for n in names])


def is_contaminant(name: str) -> tuple:
    """
    Vérifie si un nom de molécule correspond à un contaminant connu.
    Retourne (True, catégorie) ou (False, "").
    Recherche partielle (substring) insensible à la casse.
    """
    name_lower = name.lower()
    for category, names in CONTAMINANTS_BLACKLIST.items():
        for contam in names:
            if contam in name_lower or name_lower in contam:
                return True, category
    return False, ""


class LCMSApp(ctk.CTk):

    def __init__(self):
        super().__init__()
        self.title("LC-MS OSMAC Advanced v2")
        self.geometry("1650x950")
        self.startup_cx_path = None

        self.df = None
        self.strains = ["ALL"]

        # Résultat cosinus validé — pour Heatmap/ACP dédiées
        self.validated_df   = None
        self.validated_cols = None
        self.known_df       = None   # résultats batch molécules connues
        self.known_cols     = None
        self.std_rt = {}   # RT des standards (niveau 1)

        self.milieux_info = {
            # ── SOUCHE A33 ─────────────────────────────────────────────
            # Milieux 2 et 5 : soya meal REMPLACÉ par caséine peptone
            # → source d'azote facilement assimilable + alcalinisation
            # → coloration bleue turquoise observée (actinorhodine)
            "A33(1)": ("GPHF", "Glucose/Peptone/Yeast/Beef",
                       "glucose 10g, peptone 5g, yeast ext. 5g, beef ext. 5g, CaCl2 0.74g | pH 7.2"),
            "A33(2)": ("GSB*", "Glucose/Caseine/NaCl/CaCO3",
                       "glucose 10g, caseine peptone 10g, NaCl 10g, CaCO3 1g | pH alcalin"
                       " | SOYA REMPLACE PAR CASEINE PEPTONE | BLEU TURQUOISE observe"),
            "A33(3)": ("ISP2", "Yeast/Malt/Glucose",
                       "yeast ext. 4g, malt ext. 10g, glucose 4g | pH 7.3"),
            "A33(4)": ("MYM",  "Maltose/Yeast/Malt",
                       "maltose 4g, yeast ext. 4g, malt ext. 10g | pH 7.2-7.3"),
            "A33(5)": ("SM*",  "Mannitol/Caseine",
                       "mannitol 20g, caseine peptone 20g | pH alcalin"
                       " | SOYA REMPLACE PAR CASEINE PEPTONE | BLEU observe"),

            # ── SOUCHE S18 ─────────────────────────────────────────────
            "S18(1)": ("GPHF", "Glucose/Peptone/Yeast/Beef",
                       "glucose 10g, peptone 5g, yeast ext. 5g, beef ext. 5g, CaCl2 0.74g | pH 7.2"),
            "S18(2)": ("GSB*", "Glucose/Caseine/NaCl/CaCO3",
                       "glucose 10g, caseine peptone 10g, NaCl 10g, CaCO3 1g | pH alcalin"
                       " | SOYA REMPLACE PAR CASEINE PEPTONE"),
            "S18(3)": ("ISP2", "Yeast/Malt/Glucose",
                       "yeast ext. 4g, malt ext. 10g, glucose 4g | pH 7.3"),
            "S18(4)": ("MYM",  "Maltose/Yeast/Malt",
                       "maltose 4g, yeast ext. 4g, malt ext. 10g | pH 7.2-7.3"),
            "S18(5)": ("SM*",  "Mannitol/Caseine",
                       "mannitol 20g, caseine peptone 20g | pH alcalin"
                       " | SOYA REMPLACE PAR CASEINE PEPTONE"),

            # ── SOUCHE B1 ──────────────────────────────────────────────
            "B1(1)":  ("GPHF", "Glucose/Peptone/Yeast/Beef",
                       "glucose 10g, peptone 5g, yeast ext. 5g, beef ext. 5g, CaCl2 0.74g | pH 7.2"),
            "B1(2)":  ("GSB*", "Glucose/Caseine/NaCl/CaCO3",
                       "glucose 10g, caseine peptone 10g, NaCl 10g, CaCO3 1g | pH alcalin"
                       " | SOYA REMPLACE PAR CASEINE PEPTONE"),
            "B1(3)":  ("ISP2", "Yeast/Malt/Glucose",
                       "yeast ext. 4g, malt ext. 10g, glucose 4g | pH 7.3"),
            "B1(4)":  ("MYM",  "Maltose/Yeast/Malt",
                       "maltose 4g, yeast ext. 4g, malt ext. 10g | pH 7.2-7.3"),
            "B1(5)":  ("SM*",  "Mannitol/Caseine",
                       "mannitol 20g, caseine peptone 20g | pH alcalin"
                       " | SOYA REMPLACE PAR CASEINE PEPTONE"),

            # ── SOUCHE B4 ──────────────────────────────────────────────
            "B4(1)":  ("GPHF", "Glucose/Peptone/Yeast/Beef",
                       "glucose 10g, peptone 5g, yeast ext. 5g, beef ext. 5g, CaCl2 0.74g | pH 7.2"),
            "B4(2)":  ("GSB*", "Glucose/Caseine/NaCl/CaCO3",
                       "glucose 10g, caseine peptone 10g, NaCl 10g, CaCO3 1g | pH alcalin"
                       " | SOYA REMPLACE PAR CASEINE PEPTONE"),
            "B4(3)":  ("ISP2", "Yeast/Malt/Glucose",
                       "yeast ext. 4g, malt ext. 10g, glucose 4g | pH 7.3"),
            "B4(4)":  ("MYM",  "Maltose/Yeast/Malt",
                       "maltose 4g, yeast ext. 4g, malt ext. 10g | pH 7.2-7.3"),
            "B4(5)":  ("SM*",  "Mannitol/Caseine",
                       "mannitol 20g, caseine peptone 20g | pH alcalin"
                       " | SOYA REMPLACE PAR CASEINE PEPTONE"),

            # ── SOUCHE S1 ──────────────────────────────────────────────
            "S1(1)":  ("GPHF", "Glucose/Peptone/Yeast/Beef",
                       "glucose 10g, peptone 5g, yeast ext. 5g, beef ext. 5g, CaCl2 0.74g | pH 7.2"),
            "S1(2)":  ("GSB*", "Glucose/Caseine/NaCl/CaCO3",
                       "glucose 10g, caseine peptone 10g, NaCl 10g, CaCO3 1g | pH alcalin"
                       " | SOYA REMPLACE PAR CASEINE PEPTONE"),
            "S1(3)":  ("ISP2", "Yeast/Malt/Glucose",
                       "yeast ext. 4g, malt ext. 10g, glucose 4g | pH 7.3"),
            "S1(4)":  ("MYM",  "Maltose/Yeast/Malt",
                       "maltose 4g, yeast ext. 4g, malt ext. 10g | pH 7.2-7.3"),
            "S1(5)":  ("SM*",  "Mannitol/Caseine",
                       "mannitol 20g, caseine peptone 20g | pH alcalin"
                       " | SOYA REMPLACE PAR CASEINE PEPTONE"),
        }

        # Paramètres de base
        self.score_threshold     = ctk.DoubleVar(value=5)
        self.intensity_threshold = ctk.DoubleVar(value=1000)
        self.top_n               = ctk.IntVar(value=30)
        self.selected_strain     = ctk.StringVar(value="A34")
        self.search_text         = ctk.StringVar(value="")
        self.show_unknown        = ctk.BooleanVar(value=True)
        self.show_annotated      = ctk.BooleanVar(value=True)

        # Filtres scientifiques
        self.exclude_qc          = ctk.BooleanVar(value=True)
        self.only_specific       = ctk.BooleanVar(value=False)
        self.exclude_ubiquitous  = ctk.BooleanVar(value=False)
        self.remove_low_signal   = ctk.BooleanVar(value=True)

        # ✅ Filtre contaminants
        self.exclude_contaminants = ctk.BooleanVar(value=True)
        self.contam_plastif       = ctk.BooleanVar(value=True)
        self.contam_solvants      = ctk.BooleanVar(value=True)
        self.contam_milieux       = ctk.BooleanVar(value=True)
        self.contam_ubiq          = ctk.BooleanVar(value=True)

        # ✅ Paramètres cosinus
        self.sim_threshold  = ctk.DoubleVar(value=0.70)
        self.top_k_similar  = ctk.IntVar(value=3)
        self.delta_mz_max   = ctk.DoubleVar(value=20.0)

        # ✅ Recherche par masse neutre + adduct + tolérance ppm + RT
        self.neutral_mass = ctk.StringVar(value="634.1373")
        self.ppm_tol      = ctk.StringVar(value="5")
        self.adduct_mode  = ctk.StringVar(value="[M+H]+")
        self.rt_min       = ctk.StringVar(value="0.0")
        self.rt_max       = ctk.StringVar(value="99.0")

        # ✅ Comparaison inter-souches depuis le MEME fichier
        self.df2          = None
        self.df2_name     = ctk.StringVar(value="Souche 2 — non chargee")
        self.strain1_sel  = ctk.StringVar(value="ALL")
        self.strain2_sel  = ctk.StringVar(value="ALL")

        self.build_ui()

    # ─────────────────────────────────────────────────
    # UI
    # ─────────────────────────────────────────────────

    def build_ui(self):
        """Interface simplifiée : uniquement les analyses des molécules connues
        et l'affichage de leurs spectres avec les voisins du réseau moléculaire."""

        self.geometry("1250x780")
        self.minsize(1050, 650)

        left_outer = ctk.CTkFrame(self, width=310)
        left_outer.pack(side="left", fill="y", padx=8, pady=8)
        left_outer.pack_propagate(False)

        left = ctk.CTkScrollableFrame(left_outer, width=290)
        left.pack(expand=True, fill="both", padx=5, pady=5)

        right = ctk.CTkFrame(self)
        right.pack(side="right", expand=True, fill="both", padx=8, pady=8)

        ctk.CTkLabel(
            left, text="ANALYSE DES MOLÉCULES CONNUES",
            font=ctk.CTkFont(size=16, weight="bold"),
            wraplength=260, justify="center"
        ).pack(fill="x", padx=8, pady=(16, 12))

        def section(txt):
            ctk.CTkLabel(
                left, text=txt,
                font=ctk.CTkFont(size=12, weight="bold")
            ).pack(anchor="w", padx=10, pady=(15, 5))

        def btn(txt, cmd, color=None):
            opts = {"fg_color": color} if color else {}
            ctk.CTkButton(
                left, text=txt, command=cmd, height=38, **opts
            ).pack(fill="x", padx=10, pady=4)

        section("1. FICHIER DE DONNÉES")
        btn("📂 Ouvrir le fichier CX", self.load_file, "#315b7d")

        section("2. RECHERCHE ET ANALYSES")
        btn("🧪 Rechercher toutes les molécules connues (BATCH)",
            self.batch_search_known_molecules, "#1a3a6e")
        btn("🌡️ Heatmap — molécules connues", self.heatmap_known, "#28734a")
        btn("📊 ACP — molécules connues", self.pca_known, "#28734a")

        section("3. SPECTRES MS/MS ET RÉSEAU")
        btn("📥 Charger les spectres (MGF / MSP)", self.load_mgf, "#2d6a4f")
        btn("🕸️ Charger le réseau (edges CSV + GraphML)",
            self.load_network, "#2d6a4f")
        btn("🔬 Spectres des molécules connues + voisins du réseau",
            self.show_batch_spectrum_picker, "#4a235a")

        section("PARAMÈTRES")
        ctk.CTkLabel(left, text="Souche à analyser").pack(
            anchor="w", padx=12, pady=(8, 2))
        self.strain_menu = ctk.CTkOptionMenu(
            left, values=self.strains, variable=self.selected_strain)
        self.strain_menu.pack(fill="x", padx=10, pady=3)

        ctk.CTkLabel(left, text="Intensité minimale").pack(
            anchor="w", padx=12, pady=(10, 2))
        ctk.CTkEntry(
            left, textvariable=self.intensity_threshold
        ).pack(fill="x", padx=10, pady=3)

        ctk.CTkLabel(
            left,
            text="Valeurs initiales : souche A34 · intensité 1000",
            font=ctk.CTkFont(size=10), text_color="gray",
            wraplength=260, justify="left"
        ).pack(anchor="w", padx=12, pady=(6, 14))

        self.text = ctk.CTkTextbox(
            right, font=ctk.CTkFont(family="Courier", size=11))
        self.text.pack(expand=True, fill="both", padx=8, pady=8)

    # ─────────────────────────────────────────────────
    # LOG
    # ─────────────────────────────────────────────────

    def log(self, msg):
        try:
            self.text.insert("end", str(msg) + "\n")
            self.text.see("end")
        except Exception:
            pass

    # ─────────────────────────────────────────────────
    # LOAD FILE
    # ─────────────────────────────────────────────────

    def load_file(self, path=None):
        if path is None:
            path = filedialog.askopenfilename(
                initialfile="souches.cx",
                filetypes=[("Tous", "*.csv *.cx *.cx2"),
                           ("CSV", "*.csv"), ("CX", "*.cx"), ("CX2", "*.cx2")])
        if not path:
            return

        if path.endswith(".csv"):
            self.df = pd.read_csv(path)
            self.log(f"✅ CSV chargé : {path}")
        elif path.endswith(".cx") or path.endswith(".cx2"):
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.df = self.cx_to_dataframe(data)
            self.log("✅ CX chargé")

        if self.df is not None:
            self.log(f"Lignes    : {len(self.df)}")
            self.log(f"Colonnes  : {list(self.df.columns[:10])}…")
            self.strains = ["ALL"] + self.detect_strains()
            self.strain_menu.configure(values=self.strains)
            # Valeur de départ demandée : A34 si cette souche existe dans le CX.
            if "A34" in self.strains:
                self.selected_strain.set("A34")
            elif len(self.strains) > 1:
                self.selected_strain.set(self.strains[1])
            else:
                self.selected_strain.set("ALL")
            # Les anciens menus de comparaison ont été retirés de l'interface simplifiée.
            # Le menu unique de souche (self.strain_menu) est mis à jour ci-dessus.
            self.log(f"Souches   : {self.strains}")
            self.validated_df   = None
            self.validated_cols = None

    # ─────────────────────────────────────────────────
    # CX → DATAFRAME
    # ─────────────────────────────────────────────────

    def cx_to_dataframe(self, data):
        nodes = []; attributes = []
        for block in data:
            if "nodes"          in block: nodes      = block["nodes"]
            if "nodeAttributes" in block: attributes = block["nodeAttributes"]

        nodes_df = pd.DataFrame(nodes)
        if len(nodes_df) == 0:
            self.log("⚠️ Aucun node"); return pd.DataFrame()

        rows = [{"node": a.get("po"), "attribute": a.get("n"), "value": a.get("v")}
                for a in attributes]
        attr_df = pd.DataFrame(rows)
        if len(attr_df) == 0:
            return nodes_df

        pivot = attr_df.pivot_table(
            index="node", columns="attribute", values="value", aggfunc="first"
        ).reset_index()
        return nodes_df.merge(pivot, left_on="@id", right_on="node", how="left")

    # ─────────────────────────────────────────────────
    # HELPERS
    # ─────────────────────────────────────────────────

    def detect_strains(self):
        strains = set()
        for c in self.df.columns:
            if "Peak area" in c:
                m = re.search(r'_([A-Za-z0-9]+)\(', c)
                if m: strains.add(m.group(1))
        return sorted(strains)

    def get_cols(self):
        return [c for c in self.df.columns if "Peak area" in c]

    def get_short_label(self, col):
        m = re.search(r'([A-Za-z0-9]+\(\d+\))', col)
        if m: return m.group(1)
        m2 = re.search(r'_([A-Za-z0-9]+)\(', col)
        return m2.group(1) if m2 else col

    def get_short_labels(self, cols):
        return [self.get_short_label(c) for c in cols]

    def get_milieu(self, col):
        m = re.search(r'([A-Za-z0-9]+\(\d+\))', col)
        return m.group(1) if m else col

    def get_graph_medium_label(self, col):
        """Nom lisible du milieu pour les figures (sans code souche/numéro)."""
        code = self.get_milieu(col)
        m = re.search(r'\((\d+)\)$', code)
        labels = {
            "1": "GPHF",
            "2": "GSB*",
            "3": "ISP2",
            "4": "MYM",
            "5": "SM*",
        }
        return labels.get(m.group(1), code) if m else code

    def molecule_name(self, row):
        for col in ["BL_name","BL_Name","bl_name","local_name",
                    "lab_name","inhouse_name","library_name","compound_name"]:
            val = str(row.get(col, ""))
            if val not in ["nan","0","N/A","none",""] and len(val) > 2:
                return val
        gnps   = str(row.get("library_compound_name", ""))
        sirius = str(row.get("Sirius_name", ""))
        if gnps   not in ["nan","0","N/A",""] and len(gnps)   > 2: return gnps
        if sirius not in ["nan","0","N/A",""] and len(sirius) > 2: return sirius
        return f"mz_{row.get('mz','?')}"

    def get_mol_name_source(self, row):
        for col in ["BL_name","BL_Name","bl_name","local_name",
                    "lab_name","inhouse_name","library_name","compound_name"]:
            val = str(row.get(col, ""))
            if val not in ["nan","0","N/A","none",""] and len(val) > 2:
                return f"[BL] {val}", "BL"
        gnps    = str(row.get("library_compound_name", ""))
        sirius  = str(row.get("Sirius_name", ""))
        canopus = str(row.get("NPC#class", ""))
        mz      = row.get("mz", "?")
        rt      = row.get("rt", "?")
        if gnps    not in ["nan","0","N/A",""] and len(gnps)    > 2: return f"[GNPS] {gnps}",    "GNPS"
        if sirius  not in ["nan","0","N/A",""] and len(sirius)  > 2: return f"[SIRIUS] {sirius}", "SIRIUS"
        if canopus not in ["nan","0","N/A",""] and len(canopus) > 2: return f"[CLASS] {canopus}", "CANOPUS"
        try:    label = f"mz{float(mz):.4f}_rt{float(rt):.2f}"
        except: label = "unknown"
        return label, "Unknown"

    # ─────────────────────────────────────────────────
    # ✅ FILTRE CONTAMINANTS
    # ─────────────────────────────────────────────────

    def build_active_blacklist(self):
        """Construit la liste noire active selon les cases cochées."""
        active = []
        if self.contam_plastif.get():
            active.extend(CONTAMINANTS_BLACKLIST["plastifiants"])
        if self.contam_solvants.get():
            active.extend(CONTAMINANTS_BLACKLIST["solvants"])
        if self.contam_milieux.get():
            active.extend(CONTAMINANTS_BLACKLIST["milieux_culture"])
        if self.contam_ubiq.get():
            active.extend(CONTAMINANTS_BLACKLIST["ubiquitaires"])
        return [n.lower() for n in active]

    def is_contaminant_active(self, name: str):
        """Vérifie si le nom est dans la liste noire active."""
        if not self.exclude_contaminants.get():
            return False, ""
        name_lower = name.lower()
        # Catégories actives
        cats = {
            "plastifiants":   self.contam_plastif.get(),
            "solvants":       self.contam_solvants.get(),
            "milieux_culture":self.contam_milieux.get(),
            "ubiquitaires":   self.contam_ubiq.get(),
        }
        for cat, active in cats.items():
            if not active:
                continue
            for contam in CONTAMINANTS_BLACKLIST[cat]:
                if contam.lower() in name_lower or name_lower in contam.lower():
                    return True, cat
        return False, ""

    def show_excluded_contaminants(self):
        """Affiche dans le log toutes les molécules exclues si le dataset est chargé."""
        if self.df is None:
            self.log("⚠️ Aucun fichier chargé"); return

        self.text.delete("1.0", "end")
        self.text.insert("end", "🚫 MOLÉCULES EXCLUES COMME CONTAMINANTS\n"
                                "═══════════════════════════════════════\n\n")

        self.df["_mol_tmp"] = self.df.apply(self.molecule_name, axis=1)
        excluded = []
        for _, row in self.df.iterrows():
            name = row["_mol_tmp"]
            hit, cat = self.is_contaminant_active(name)
            if hit:
                excluded.append((name, cat))

        if not excluded:
            self.text.insert("end", "✅ Aucun contaminant détecté dans ce dataset\n")
        else:
            by_cat = {}
            for name, cat in excluded:
                by_cat.setdefault(cat, []).append(name)
            for cat, names in by_cat.items():
                self.text.insert("end", f"\n── {cat.upper()} ({len(names)}) ──\n")
                for n in names:
                    self.text.insert("end", f"  • {n}\n")

        self.log(f"\n📊 Total exclus : {len(excluded)}")

    # ─────────────────────────────────────────────────
    # FILTER DATA
    # ─────────────────────────────────────────────────

    def filtered_df(self):
        df   = self.df.copy()
        cols = self.get_cols()

        if self.exclude_qc.get():
            cols = [c for c in cols if "_QC_" not in c]
            if not cols:
                self.log("⚠️ Aucune colonne après exclusion QC"); return df, []

        for c in cols:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)

        if "secondary_score" in df.columns:
            df["secondary_score"] = pd.to_numeric(
                df["secondary_score"], errors="coerce").fillna(0)
            df = df[df["secondary_score"] >= float(self.score_threshold.get())]

        df["mol"] = df.apply(self.molecule_name, axis=1)

        # ✅ Exclure contaminants
        if self.exclude_contaminants.get():
            before = len(df)
            mask = df["mol"].apply(lambda n: not self.is_contaminant_active(n)[0])
            df   = df[mask]
            excl = before - len(df)
            if excl > 0:
                self.log(f"🚫 {excl} contaminant(s) exclus")

        if not self.show_annotated.get():
            df = df[df["mol"].str.startswith("mz_")]
        if not self.show_unknown.get():
            df = df[~df["mol"].str.startswith("mz_")]

        strain = self.selected_strain.get()
        if strain != "ALL":
            cols = [c for c in cols if f"_{strain}(" in c]
            if not cols:
                self.log(f"⚠️ Aucune colonne pour {strain}"); return df, []

        df["max_signal"] = df[cols].max(axis=1)
        df = df[df["max_signal"] >= float(self.intensity_threshold.get())]

        if self.only_specific.get():
            mean_sig = df[cols].mean(axis=1) + 1
            df = df[(df["max_signal"] / mean_sig) > 3]

        if self.exclude_ubiquitous.get():
            presence = (df[cols] > 0).sum(axis=1)
            df = df[presence < len(cols) * 0.8]

        if self.remove_low_signal.get():
            df = df[df["max_signal"] >= 100]

        kw = self.search_text.get().lower().strip()
        if kw:
            is_numeric_query = False
            try:
                float(kw)
                is_numeric_query = True
            except ValueError:
                pass
            # ✅ Correctif : un m/z tapé pour chercher un spectre ne doit pas
            # être utilisé comme filtre texte sur les noms (ça viderait le
            # tableau avant même la recherche par m/z dans show_spectrum_*).
            if not is_numeric_query:
                df = df[df["mol"].astype(str).str.lower().str.contains(kw, na=False)]

        return df, cols

    # ─────────────────────────────────────────────────
    # ✅ SIMILARITÉ COSINUS — avec filtre Δmz + export validés
    # ─────────────────────────────────────────────────

    def cosine_similarity_search(self):
        """
        Pour chaque inconnue : calcule la similarité cosinus du profil
        d'intensité OSMAC vs toutes les annotées.
        Filtre Δmz pour éviter les faux positifs chimiques.
        Exporte une liste propre → utilisable en Heatmap/ACP dédiées.
        """
        if self.df is None:
            self.log("⚠️ Aucun fichier chargé"); return

        df, cols = self.filtered_df()
        df = df.copy()
        for c in cols:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
        if len(df) == 0:
            self.log("⚠️ Aucune donnée après filtrage"); return

        names_sources  = df.apply(self.get_mol_name_source, axis=1)
        df["mol_name"] = [x[0] for x in names_sources]
        df["source"]   = [x[1] for x in names_sources]

        df_ann = df[df["source"] != "Unknown"].copy().reset_index(drop=True)
        df_unk = df[df["source"] == "Unknown"].copy().reset_index(drop=True)

        seuil     = float(self.sim_threshold.get())
        top_k     = int(self.top_k_similar.get())
        delta_max = float(self.delta_mz_max.get())
        milieux   = [self.get_milieu(c) for c in cols]

        self.text.delete("1.0", "end")
        self.text.insert("end",
            "🧬 SIMILARITÉ COSINUS — INCONNUES → ANNOTÉES\n"
            "═══════════════════════════════════════════════\n\n"
            f"Seuil cosinus  : ≥ {seuil:.2f}\n"
            f"Δmz max        : ≤ {delta_max:.1f} Da  ← filtre faux positifs\n"
            f"Top-K          : {top_k}\n"
            f"Contaminants   : {'exclus ✅' if self.exclude_contaminants.get() else 'inclus ⚠️'}\n\n"
            "⚠️  La similarité compare les PROFILS d'intensité OSMAC\n"
            "   et NON les spectres MS/MS.\n"
            "   Un Δmz élevé = faux positif (profil similaire, molécule différente)\n\n"
        )

        self.log(f"Annotées  : {len(df_ann)}")
        self.log(f"Inconnues : {len(df_unk)}")

        if len(df_ann) == 0 or len(df_unk) == 0:
            self.log("⚠️ Pas assez de données pour la comparaison"); return

        X_ann = np.log1p(df_ann[cols].values.astype(float))
        X_unk = np.log1p(df_unk[cols].values.astype(float))
        sim_matrix = cosine_similarity(X_unk, X_ann)

        rows_result  = []   # pour Excel
        rows_valid   = []   # ✅ molécules validées → Heatmap/ACP

        n_found = 0
        n_rejected_dmz = 0

        for i, (_, unk_row) in enumerate(df_unk.iterrows()):
            try:    mz_u = float(unk_row.get("mz", 0))
            except: mz_u = 0
            try:    rt_u = float(unk_row.get("rt", 0))
            except: rt_u = 0

            formula_u = str(unk_row.get("Sirius_molecularFormula",
                            unk_row.get("molecular_formula", "Non déterminée")))
            if formula_u in ["nan", "", "None"]: formula_u = "Non déterminée"

            sim_vec   = sim_matrix[i]
            top_k_idx = np.argsort(sim_vec)[::-1][:top_k * 3]  # prendre large

            valid_matches = []
            for ann_i in top_k_idx:
                score = sim_vec[ann_i]
                if score < seuil:
                    break

                ann_row = df_ann.iloc[ann_i]
                try:    mz_a = float(ann_row.get("mz", 0))
                except: mz_a = 0
                delta_mz = abs(mz_u - mz_a)

                # ✅ Filtre Δmz — rejeter si trop différent chimiquement
                if delta_mz > delta_max:
                    n_rejected_dmz += 1
                    continue

                valid_matches.append((ann_i, score, delta_mz))
                if len(valid_matches) >= top_k:
                    break

            if not valid_matches:
                continue

            n_found += 1

            int_unk = {self.get_milieu(c): float(unk_row[c]) for c in cols}
            max_mil_u  = max(int_unk, key=int_unk.get)
            max_val_u  = int_unk[max_mil_u]
            detected_u = [m for m, v in int_unk.items() if v > 0]

            self.text.insert("end",
                f"{'─'*55}\n"
                f"❓ INCONNUE : mz={mz_u:.4f} | RT={rt_u:.2f} min\n"
                f"   Formule SIRIUS : {formula_u}\n"
                f"   Milieu max     : {max_mil_u} ({max_val_u:.0f})\n"
                f"   Détectée dans  : {', '.join(detected_u)}\n\n"
            )

            best_score = 0
            best_name  = ""

            for rank, (ann_i, score, delta_mz) in enumerate(valid_matches):
                ann_row        = df_ann.iloc[ann_i]
                ann_name       = ann_row["mol_name"]
                ann_src        = ann_row["source"]
                ann_name_clean = (ann_name
                    .replace("[BL] ","").replace("[GNPS] ","")
                    .replace("[SIRIUS] ","").replace("[CLASS] ",""))

                try:    mz_a = float(ann_row.get("mz", 0))
                except: mz_a = 0
                try:    rt_a = float(ann_row.get("rt", 0))
                except: rt_a = 0

                formula_a  = str(ann_row.get("Sirius_molecularFormula",
                                 ann_row.get("molecular_formula", "")))
                npc_class  = str(ann_row.get("NPC#class", ""))
                npc_path   = str(ann_row.get("NPC#pathway", ""))

                bar_len = int(score * 20)
                bar     = "█" * bar_len + "░" * (20 - bar_len)
                niveau  = ("🟢 TRÈS SIMILAIRE" if score >= 0.90 else
                           "🟡 SIMILAIRE"      if score >= 0.70 else
                           "🟠 MODÉRÉ"         if score >= 0.50 else
                           "🔴 FAIBLE")

                self.text.insert("end",
                    f"  #{rank+1} [{ann_src}] {ann_name_clean}\n"
                    f"      Cosinus : [{bar}] {score:.4f} — {niveau}\n"
                    f"      mz={mz_a:.4f} | RT={rt_a:.2f} | Δmz={delta_mz:.4f} Da ✅\n"
                    f"      Formule : {formula_a if formula_a not in ['nan',''] else 'n/a'}\n"
                    f"      NPC     : {npc_path} / {npc_class}\n\n"
                )

                rows_result.append({
                    "Inconnue_mz":       round(mz_u, 4),
                    "Inconnue_RT":       round(rt_u, 2),
                    "Inconnue_Formule":  formula_u,
                    "Inconnue_MilieuMax":max_mil_u,
                    "Inconnue_IntMax":   round(max_val_u, 0),
                    "Inconnue_Milieux":  ", ".join(detected_u),
                    "Rang":              rank + 1,
                    "Annotée_Nom":       ann_name_clean,
                    "Annotée_Source":    ann_src,
                    "Annotée_mz":        round(mz_a, 4),
                    "Annotée_RT":        round(rt_a, 2),
                    "Annotée_Formule":   formula_a if formula_a not in ["nan",""] else "",
                    "Delta_mz_Da":       round(delta_mz, 4),
                    "NPC_Pathway":       npc_path if npc_path not in ["nan",""] else "",
                    "NPC_Class":         npc_class if npc_class not in ["nan",""] else "",
                    "Cosinus_Score":     round(score, 4),
                    "Niveau":            niveau.split(" ", 1)[1] if " " in niveau else niveau,
                    "Filtre_Δmz":        f"≤ {delta_max} Da ✅",
                    "Note":              "Profil OSMAC similaire — MS/MS requis pour confirmation",
                })

                # ✅ Meilleur match → pour liste validée
                if score > best_score:
                    best_score = score
                    best_name  = ann_name_clean

            # ✅ Ajouter inconnue dans la liste validée avec son meilleur nom candidat
            valid_row = {c: float(unk_row[c]) for c in cols}
            valid_row["mol"]          = f"[~{best_name[:25]}] mz={mz_u:.4f}"
            valid_row["mol_name"]     = f"[CANDIDAT] {best_name}"
            valid_row["source"]       = "Cosinus_Validé"
            valid_row["mz"]           = mz_u
            valid_row["rt"]           = rt_u
            valid_row["cosinus_score"]= best_score
            valid_row["max_signal"]   = max_val_u
            rows_valid.append(valid_row)

        # ✅ Ajouter aussi toutes les annotées (non contaminants) dans la liste validée
        for _, row in df_ann.iterrows():
            valid_row = {c: float(row[c]) for c in cols}
            ann_name  = row["mol_name"]
            clean     = (ann_name.replace("[BL] ","").replace("[GNPS] ","")
                                 .replace("[SIRIUS] ","").replace("[CLASS] ",""))
            valid_row["mol"]           = clean
            valid_row["mol_name"]      = ann_name
            valid_row["source"]        = row["source"]
            valid_row["mz"]            = row.get("mz", 0)
            valid_row["rt"]            = row.get("rt", 0)
            valid_row["cosinus_score"] = 1.0
            try:    valid_row["max_signal"] = max(float(row[c]) for c in cols)
            except: valid_row["max_signal"] = 0
            rows_valid.append(valid_row)

        # ✅ Stocker pour Heatmap/ACP dédiées
        if rows_valid:
            self.validated_df   = pd.DataFrame(rows_valid)
            self.validated_cols = cols
            self.log(f"\n✅ {len(rows_valid)} molécules stockées pour Heatmap/ACP ★")
        else:
            self.validated_df = None

        # Résumé
        self.log(f"\n📊 RÉSUMÉ SIMILARITÉ COSINUS")
        self.log(f"   Inconnues analysées     : {len(df_unk)}")
        self.log(f"   Inconnues avec match    : {n_found}")
        self.log(f"   Rejetés (Δmz > {delta_max} Da) : {n_rejected_dmz}")
        self.log(f"   Annotées incluses       : {len(df_ann)}")
        self.log(f"   → Liste validée totale  : {len(rows_valid)} molécules")
        self.log(f"\n💡 Utilisez 'Heatmap — Molécules validées ★' et 'PCA — Molécules validées ★'")

        if not rows_result:
            self.log(f"\n⚠️ Aucun match après filtre Δmz ≤ {delta_max} Da")
            self.log(f"   → Essayez d'augmenter le Δmz max ou baisser le seuil cosinus")
            return

        result_df = pd.DataFrame(rows_result)

        # Export Excel
        path = filedialog.asksaveasfilename(
            defaultextension=".xlsx",
            filetypes=[("Excel", "*.xlsx"), ("CSV", "*.csv")],
            title="Exporter similarités cosinus validées"
        )
        if not path: return

        if path.endswith(".xlsx"):
            with pd.ExcelWriter(path, engine="openpyxl") as writer:
                result_df.to_excel(writer, sheet_name="Tous résultats", index=False)

                ts = result_df[result_df["Cosinus_Score"] >= 0.90]
                if len(ts) > 0:
                    ts.to_excel(writer, sheet_name="Très similaires ≥0.90", index=False)

                sim = result_df[(result_df["Cosinus_Score"] >= 0.70) &
                                (result_df["Cosinus_Score"] < 0.90)]
                if len(sim) > 0:
                    sim.to_excel(writer, sheet_name="Similaires 0.70-0.90", index=False)

                # ✅ Feuille liste validée complète
                if self.validated_df is not None:
                    vdf = self.validated_df.copy()
                    export_cols = ["mol", "source", "mz", "rt", "cosinus_score",
                                   "max_signal"] + cols
                    export_cols = [c for c in export_cols if c in vdf.columns]
                    vdf[export_cols].sort_values(
                        "max_signal", ascending=False
                    ).to_excel(writer, sheet_name="✅ Liste validée Heatmap-ACP", index=False)

                for src in ["BL", "GNPS", "SIRIUS", "CANOPUS"]:
                    s = result_df[result_df["Annotée_Source"] == src]
                    if len(s) > 0:
                        s.to_excel(writer, sheet_name=f"Source_{src}", index=False)

            self.log(f"✅ Export Excel : {path}")
        elif path.endswith(".csv"):
            result_df.to_csv(path, index=False, sep=";")
            self.log(f"✅ Export CSV : {path}")

    # ─────────────────────────────────────────────────
    # ✅ HEATMAP — MOLÉCULES VALIDÉES
    # ─────────────────────────────────────────────────

    def heatmap_validated(self):
        """Heatmap uniquement sur les molécules validées par cosinus."""
        if self.validated_df is None or self.validated_cols is None:
            self.log("⚠️ Lancez d'abord '🧬 Similarité Cosinus' pour générer la liste validée")
            return
        self._draw_heatmap(self.validated_df, self.validated_cols,
                           title_suffix="— Molécules validées ★")

    def heatmap(self):
        """Heatmap sur toutes les molécules filtrées."""
        if self.df is None: return
        df, cols = self.filtered_df()
        if len(df) == 0:
            self.log("⚠️ Aucune molécule après filtrage"); return
        self._draw_heatmap(df, cols, title_suffix="— Toutes molécules")

    def heatmap_known(self):
        """
        Heatmap dédiée aux molécules connues trouvées par le batch.
        Labels = nom de la molécule + classe.
        Palette divergente pour mieux visualiser les différences inter-milieux.
        """
        if self.known_df is None:
            self.log("⚠️ Lancez d'abord '🧪 Recherche BATCH' pour générer les données")
            return

        df   = self.known_df.copy()
        cols = self.known_cols

        # ✅ Exclusion des faux positifs / contaminations croisées, spécifique à la souche
        # actuellement sélectionnée (menu "Souche") - voir EXCLUDED_FROM_FIGURES_BY_STRAIN
        current_strain = self.selected_strain.get()
        excluded_list = get_excluded_for_strain(current_strain)
        # ✅ Correctif : la colonne "mol" contient "Nom\n(Classe)", pas juste le nom -
        # on compare seulement la partie avant le retour à la ligne.
        mol_plain = df["mol"].str.split("\n").str[0]
        n_before = len(df)
        df = df[~mol_plain.isin(excluded_list)]
        n_excl = n_before - len(df)
        if n_excl:
            excluded_present = [m for m in excluded_list if m in mol_plain.values]
            self.log(f"   ({n_excl} molécule(s) exclue(s) pour la souche {current_strain} : "
                     f"{', '.join(excluded_present)})")
        if "MSI_level" in df.columns:
            _n0 = len(df)
            df = df[df["MSI_level"].isin(FIGURE_LEVELS)]
            if len(df) < _n0:
                self.log(f"   ({_n0 - len(df)} candidat(s) non annoté(s) retiré(s) de la figure)")
        if df.empty:
            self.log("⚠️ Aucune molécule après exclusion manuelle"); return
        short_cols = [self.get_graph_medium_label(c) for c in cols]

        # Matrice log10
        mat = np.log10(df[cols].astype(float) + 1)
        mat.index   = df["mol"]
        mat.columns = short_cols

        # ✅ Correctif lisibilité : une étiquette "Nom\n(Classe)" sur 2 lignes
        # déborde sur la ligne voisine dans une heatmap dense - on la remet sur
        # une seule ligne ("Nom (Classe)") pour éliminer le chevauchement visuel.
        mat.index = mat.index.str.replace("\n(", " (", regex=False)

        # Trier par intensité max décroissante
        mat = mat.loc[mat.max(axis=1).sort_values(ascending=False).index]

        n_mol  = len(mat)
        n_col  = len(short_cols)
        fig, ax = plt.subplots(
            figsize=(max(10, n_col * 1.1), max(8, n_mol * 0.55)))

        sns.heatmap(
            mat,
            cmap       = "RdYlGn",
            linewidths = 0.4,
            linecolor  = "white",
            ax         = ax,
            annot      = (n_mol <= 40),   # valeurs si ≤40 molécules
            fmt        = ".1f",
            annot_kws  = {"size": 7},
            cbar_kws   = {"label": "log₁₀(Intensité + 1)"},
            vmin       = 0,
        )
        ax.tick_params(axis="y", labelsize=max(6, min(10, 400 // max(n_mol, 1))), labelrotation=0)
        ax.tick_params(axis="x", labelrotation=30)

        strain = self.selected_strain.get()
        ax.set_title(
            f"Heatmap — Molécules connues · Souche {strain}",
            fontsize=13, fontweight="bold", pad=12,
        )
        ax.set_xlabel("Milieux de culture", fontsize=11)
        ax.set_ylabel("Molécule connue (classe)", fontsize=11)

        # Rotation labels Y lisibles
        ax.set_yticklabels(
            ax.get_yticklabels(), fontsize=8, rotation=0)
        ax.set_xticklabels(
            ax.get_xticklabels(), rotation=45, ha="right",
            fontsize=9, fontweight="bold")

        # Ligne séparatrice entre souches si plusieurs
        souches_vues = []
        for i, col in enumerate(short_cols):
            m = re.match(r'([A-Za-z0-9]+)\(', col)
            if m:
                s = m.group(1)
                if s not in souches_vues:
                    souches_vues.append(s)
                    if i > 0:
                        ax.axvline(x=i, color="white", linewidth=3, zorder=5)

        plt.tight_layout()
        plt.show()
        self.log(f"✅ Heatmap molécules connues — {n_mol} molécules × {n_col} milieux")

    # ─────────────────────────────────────────────────

    def pca_known(self):
        """
        ACP dédiée aux molécules connues trouvées par le batch.
        - Biplot : points = milieux, flèches = molécules connues
        - Couleur flèches par classe (Siderophore, Polyketide, DKP...)
        - Labels directs sur toutes les flèches (molécules connues)
        """
        if self.known_df is None:
            self.log("⚠️ Lancez d'abord '🧪 Recherche BATCH' pour générer les données")
            return

        df   = self.known_df.copy()
        cols = self.known_cols

        # ✅ Exclusion des faux positifs / contaminations croisées, spécifique à la souche
        # actuellement sélectionnée - voir EXCLUDED_FROM_FIGURES_BY_STRAIN
        current_strain = self.selected_strain.get()
        excluded_list = get_excluded_for_strain(current_strain)
        # ✅ Correctif : la colonne "mol" contient "Nom\n(Classe)", pas juste le nom.
        mol_plain = df["mol"].str.split("\n").str[0]
        n_before = len(df)
        df = df[~mol_plain.isin(excluded_list)]
        n_excl = n_before - len(df)
        if n_excl:
            excluded_present = [m for m in excluded_list if m in mol_plain.values]
            self.log(f"   ({n_excl} molécule(s) exclue(s) pour la souche {current_strain} : "
                     f"{', '.join(excluded_present)})")
        if "MSI_level" in df.columns:
            _n0 = len(df)
            df = df[df["MSI_level"].isin(FIGURE_LEVELS)]
            if len(df) < _n0:
                self.log(f"   ({_n0 - len(df)} candidat(s) non annoté(s) retiré(s) de la figure)")
        if df.empty:
            self.log("⚠️ Aucune molécule après exclusion manuelle"); return

        short_cols = [self.get_graph_medium_label(c) for c in cols]
        n_samples  = len(short_cols)   # milieux = échantillons pour l'ACP
        n_features = len(df)           # molécules = variables

        if n_samples < 3:
            self.log("⚠️ Minimum 3 milieux requis pour l'ACP"); return

        # ── Matrice (milieux × molécules) ──
        X = np.log1p(df[cols].astype(float).values.T)   # (n_milieux, n_mol)

        # ── PCA ──
        n_comp = min(2, n_samples - 1, n_features)
        X_c    = X - X.mean(axis=0)
        pca    = PCA(n_components=n_comp)
        scores = pca.fit_transform(X_c)    # (n_milieux, 2)
        loads  = pca.components_.T         # (n_mol, 2)
        pc1v   = pca.explained_variance_ratio_[0] * 100
        pc2v   = pca.explained_variance_ratio_[1] * 100

        mol_names = df["mol"].values

        # ── Couleurs par classe ──
        classes_brutes = [n.split("\n(")[-1].rstrip(")") if "\n(" in n else "Autre"
                          for n in mol_names]
        unique_cls  = sorted(set(classes_brutes))
        palette_cls = plt.cm.tab20.colors
        cls_colors  = {c: palette_cls[i % len(palette_cls)]
                       for i, c in enumerate(unique_cls)}
        arrow_colors = [cls_colors[c] for c in classes_brutes]

        # ── Normalisation flèches ──
        scale = 0.85 * max(
            np.abs(scores[:, 0]).max(),
            np.abs(scores[:, 1]).max()
        ) / (np.sqrt(loads[:, 0]**2 + loads[:, 1]**2).max() + 1e-10)

        # ── Figure ──
        fig, ax = plt.subplots(figsize=(13, 10))

        # Cercle unité
        theta = np.linspace(0, 2 * np.pi, 300)
        r     = scale * np.sqrt(loads[:, 0]**2 + loads[:, 1]**2).max()
        ax.plot(r * np.cos(theta), r * np.sin(theta),
                "k--", lw=0.5, alpha=0.3)

        # Points milieux
        color_pts = plt.cm.Set1.colors
        for i, (sx, sy) in enumerate(scores):
            ax.scatter(sx, sy, s=140, color=color_pts[i % len(color_pts)],
                       zorder=5, edgecolors="white", linewidths=1.2)
            ax.annotate(
                short_cols[i], (sx, sy),
                textcoords="offset points", xytext=(8, 5),
                fontsize=10, fontweight="bold",
                color=color_pts[i % len(color_pts)],
            )

        # Flèches molécules connues
        _pca_label_fontsize = max(6.0, min(7.5, 260 / max(n_features, 1)))
        for j, (lx, ly) in enumerate(loads):
            ax.annotate(
                "", xy=(lx * scale, ly * scale), xytext=(0, 0),
                arrowprops=dict(
                    arrowstyle="->",
                    color=arrow_colors[j],
                    lw=1.8,
                    mutation_scale=14,
                )
            )
            # Label court (sans classe)
            label_short = mol_names[j].split("\n(")[0]
            if len(label_short) > 22:
                label_short = label_short[:21] + "…"
            ax.text(
                lx * scale * 1.08, ly * scale * 1.08,
                label_short,
                fontsize=_pca_label_fontsize,
                color=arrow_colors[j],
                ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.15", fc="white",
                          ec=arrow_colors[j], alpha=0.75, lw=0.6),
            )

        # Légende classes
        handles = [
            plt.Line2D([0], [0], color=cls_colors[c], lw=2.5, label=c)
            for c in unique_cls
        ]
        ax.legend(
            handles=handles, title="Classe", fontsize=7,
            title_fontsize=8,
            loc="upper left",
            bbox_to_anchor=(1.01, 1),
            borderaxespad=0,
            framealpha=0.92, ncol=1,
        )
        plt.tight_layout(rect=[0, 0, 0.82, 1])

        ax.axhline(0, color="grey", lw=0.5, ls="--")
        ax.axvline(0, color="grey", lw=0.5, ls="--")
        ax.set_xlabel(f"PC1 ({pc1v:.1f}% variance)", fontsize=11)
        ax.set_ylabel(f"PC2 ({pc2v:.1f}% variance)", fontsize=11)
        strain = self.selected_strain.get()
        ax.set_title(
            f"ACP — Molécules connues · Souche {strain} · "
            f"{n_features} molécules · {n_samples} milieux",
            fontsize=13, fontweight="bold", pad=12,
        )
        plt.tight_layout()
        plt.show()
        self.log(f"✅ ACP molécules connues — {n_features} variables × {n_samples} milieux "
                 f"| PC1={pc1v:.1f}% PC2={pc2v:.1f}%")

        # ✅ Export précis des loadings (coordonnées PC1/PC2 de chaque molécule)
        # + échantillon le plus proche de chaque vecteur (produit scalaire normalisé max)
        self.log("   Loadings exacts (triés par force du vecteur, |PC1|²+|PC2|² décroissant) :")
        norms_scores = np.sqrt((scores**2).sum(axis=1)) + 1e-12
        order = np.argsort(-(loads[:, 0]**2 + loads[:, 1]**2))
        for j in order:
            lx, ly = loads[j]
            # cosinus entre le vecteur-molécule et chaque échantillon -> échantillon le plus proche
            cos_sims = [(lx*scores[i,0] + ly*scores[i,1]) / (norms_scores[i]*np.sqrt(lx**2+ly**2)+1e-12)
                        for i in range(n_samples)]
            best_i = int(np.argmax(cos_sims))
            self.log(f"     • {mol_names[j].split(chr(10))[0]:<30s} "
                     f"PC1={lx:+.4f}  PC2={ly:+.4f}  → le plus proche de {short_cols[best_i]} "
                     f"(cos={cos_sims[best_i]:+.2f})")

    def _draw_heatmap(self, df, cols, title_suffix=""):
        df = df.copy()
        for c in cols:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)

        df["max_signal"] = df[cols].max(axis=1)
        n = int(self.top_n.get())

        if "mol" not in df.columns:
            df["mol"] = df.apply(self.molecule_name, axis=1)

        df = df.drop_duplicates(subset=["mol"])
        df = df.sort_values("max_signal", ascending=False).head(n)

        heat         = np.log10(df[cols] + 1)
        heat.index   = df["mol"]
        short_cols   = self.get_short_labels(cols)
        heat.columns = short_cols

        strain = self.selected_strain.get()
        titre  = f"Souche {strain}" if strain != "ALL" else "Toutes souches"

        fig, ax = plt.subplots(figsize=(max(12, len(cols)*0.7),
                                        max(10, len(df)*0.4)))
        sns.heatmap(heat, cmap="viridis", linewidths=0.3, linecolor="white",
                    ax=ax, cbar_kws={"label": "log10(Intensité + 1)"})
        ax.set_title(f"LC-MS OSMAC Heatmap — {titre} {title_suffix}",
                     fontsize=13, fontweight="bold")
        ax.set_xlabel("Milieux", fontsize=11)
        ax.set_ylabel("Molécules", fontsize=11)
        ylabels = [l.get_text() for l in ax.get_yticklabels()]
        ax.set_yticklabels([l[:45]+"…" if len(l)>45 else l for l in ylabels], fontsize=7)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right",
                           fontsize=9, fontweight="bold")

        souches_vues = []
        for i, col in enumerate(short_cols):
            m = re.match(r'([A-Za-z0-9]+)\(', col)
            if m:
                s = m.group(1)
                if s not in souches_vues:
                    souches_vues.append(s)
                    if i > 0:
                        ax.axvline(x=i, color='white', linewidth=3, zorder=5)

        plt.tight_layout()
        plt.show()
        self.log(f"✅ Heatmap affichée ({len(df)} molécules) {title_suffix}")

    # ─────────────────────────────────────────────────
    # ✅ PCA — MOLÉCULES VALIDÉES
    # ─────────────────────────────────────────────────

    def pca_validated(self):
        """PCA uniquement sur les molécules validées par cosinus."""
        if self.validated_df is None or self.validated_cols is None:
            self.log("⚠️ Lancez d'abord '🧬 Similarité Cosinus' pour générer la liste validée")
            return
        self._draw_pca(self.validated_df, self.validated_cols,
                       title_suffix="— Molécules validées ★")

    def pca_analysis(self):
        """PCA sur toutes les molécules filtrées."""
        if self.df is None:
            self.log("⚠️ Aucun fichier chargé"); return
        df, cols = self.filtered_df()
        self._draw_pca(df, cols, title_suffix="— Toutes molécules")

    def _draw_pca(self, df, cols, title_suffix=""):
        """
        PCA améliorée :
        - Sélection top-500 molécules par variance (évite l'écrasement StandardScaler)
        - Centrage sans réduction (meilleur pour LC-MS)
        - Flèches grandes et bien proportionnées au cercle (ARROW_RADIUS)
        - Déconfliction verticale des labels
        - Couleurs spéciales : ★ Validé cosinus (vert foncé)
        """
        df = df.copy()
        for c in cols:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
        if len(df) < 3:
            self.log("⚠️ Pas assez de molécules (minimum 3)"); return

        names_sources  = df.apply(self.get_mol_name_source, axis=1)
        df["mol_name"] = [x[0] for x in names_sources]

        # ── Noms courts milieux ──────────────────────────
        short_names = []
        for c in cols:
            m = re.search(r'([A-Za-z0-9]+\(\d+\))', c)
            short_names.append(self.get_graph_medium_label(c))

        souche_name = "Souche"
        if short_names:
            m2 = re.match(r'([A-Za-z0-9]+)\(', short_names[0])
            if m2: souche_name = m2.group(1)

        mol_names_all = df["mol_name"].values

        # ── Matrice (n_milieux × n_mol) log-transformée ──
        X_raw      = df[cols].values.T.astype(float)
        X_raw      = np.log1p(X_raw)
        n_samples, n_features = X_raw.shape

        self.log(f"  Matrice : {n_samples} échantillons × {n_features} molécules")

        n_comp = min(2, n_samples - 1, n_features)
        if n_comp < 2:
            self.log("⚠️ Pas assez d'échantillons pour 2 composantes"); return

        # ── Sélection top-500 par variance ───────────────
        # Avec peu d'échantillons et beaucoup de molécules,
        # StandardScaler écrase tout → 1 seul loading domine.
        # On garde les 500 molécules les plus variables AVANT PCA.
        N_TOP       = min(500, n_features)
        variances   = np.var(X_raw, axis=0)
        top_var_idx = np.argsort(variances)[::-1][:N_TOP]
        X_sel       = X_raw[:, top_var_idx]
        mol_names   = mol_names_all[top_var_idx]
        self.log(f"  Top {N_TOP} molécules sélectionnées (variance)")

        # ── PCA — centrage sans réduction ────────────────
        X_centered = X_sel - X_sel.mean(axis=0)
        pca        = PCA(n_components=n_comp)
        X_pca      = pca.fit_transform(X_centered)
        pc1_var    = pca.explained_variance_ratio_[0] * 100
        pc2_var    = pca.explained_variance_ratio_[1] * 100

        # ── Loadings ─────────────────────────────────────
        loadings         = pca.components_.T          # (N_TOP, 2)
        loading_strength = np.sqrt(loadings[:,0]**2 + loadings[:,1]**2)

        # Direction unitaire (pour contrôle de la longueur des flèches)
        norm_per  = loading_strength + 1e-10
        load_dir  = loadings / norm_per[:, np.newaxis]

        ann_idx = np.array([i for i in np.argsort(loading_strength)[::-1]
                            if not mol_names[i].startswith("mz")])
        unk_idx = np.array([i for i in np.argsort(loading_strength)[::-1]
                            if mol_names[i].startswith("mz")])

        n_ann          = min(10, len(ann_idx))
        n_unk_show     = min(max(15 - n_ann, 0), len(unk_idx))
        display_ann    = list(ann_idx[:n_ann])
        display_unk    = list(unk_idx[:n_unk_show])
        display_idx    = display_ann + display_unk

        self.log(f"  Annotées affichées  : {n_ann}")
        self.log(f"  Inconnues affichées : {n_unk_show}")

        # ── Couleurs milieux ──────────────────────────────
        color_palette  = plt.cm.tab10.colors
        unique_milieux = sorted(set(short_names))
        milieu_colors  = {m: color_palette[i % len(color_palette)]
                          for i, m in enumerate(unique_milieux)}

        # ── Figure ────────────────────────────────────────
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(24, 10))
        fig.suptitle(
            f"LC-MS OSMAC — Souche {souche_name} {title_suffix}",
            fontsize=14, fontweight="bold", y=1.01
        )

        n_pts  = len(short_names)
        angles = np.linspace(0, 2 * np.pi, n_pts, endpoint=False)

        # ── AX1 — scores PCA ─────────────────────────────
        for i, name in enumerate(short_names):
            ax1.scatter(X_pca[i,0], X_pca[i,1],
                        color=milieu_colors[name], s=220, zorder=5)

        rx1 = (X_pca[:,0].max() - X_pca[:,0].min() + 1e-6) * 0.06
        ry1 = (X_pca[:,1].max() - X_pca[:,1].min() + 1e-6) * 0.06

        for i, name in enumerate(short_names):
            info = self.milieux_info.get(name, None)
            lbl  = f"{name} ({info[0]})" if info else name
            dx   = np.cos(angles[i]) * rx1
            dy   = np.sin(angles[i]) * ry1
            ax1.text(X_pca[i,0]+dx, X_pca[i,1]+dy, lbl,
                     fontsize=10, fontweight="bold", ha="center", va="center")

        handles = [plt.Line2D([0],[0], marker='o', color='w',
                               markerfacecolor=milieu_colors[m], markersize=10, label=m)
                   for m in unique_milieux]
        ax1.legend(handles=handles, title="Milieu", fontsize=9, loc="best")
        ax1.set_xlabel(f"PC1 ({pc1_var:.1f}%)", fontsize=12)
        ax1.set_ylabel(f"PC2 ({pc2_var:.1f}%)", fontsize=12)
        ax1.set_title(f"PCA — Échantillons {souche_name}",
                      fontsize=13, fontweight="bold", pad=12)
        ax1.grid(True, alpha=0.3)
        ax1.axhline(0, color='gray', linewidth=0.5)
        ax1.axvline(0, color='gray', linewidth=0.5)
        rx = (X_pca[:,0].max() - X_pca[:,0].min() + 1e-6) * 0.30
        ry = (X_pca[:,1].max() - X_pca[:,1].min() + 1e-6) * 0.30
        ax1.set_xlim(X_pca[:,0].min()-rx, X_pca[:,0].max()+rx)
        ax1.set_ylim(X_pca[:,1].min()-ry, X_pca[:,1].max()+ry)

        # ── AX2 — biplot ──────────────────────────────────
        pca_max      = max(np.max(np.abs(X_pca)), 1e-6)
        ARROW_RADIUS = pca_max * 0.65          # cercle de référence
        load_max_val = (loading_strength[display_idx].max()
                        if display_idx else 1.0) + 1e-10
        LIM   = max(ARROW_RADIUS * 1.45, pca_max * 1.25)
        BOUND = LIM * 0.80
        offset = ARROW_RADIUS * 0.15

        # Points échantillons
        pt_r = pca_max * 0.10
        for i, name in enumerate(short_names):
            ax2.scatter(X_pca[i,0], X_pca[i,1],
                        color=milieu_colors[name], s=220, zorder=5)
            info = self.milieux_info.get(name, None)
            lbl  = f"{name}\n({info[0]})" if info else name
            dx2  = np.cos(angles[i]) * pt_r
            dy2  = np.sin(angles[i]) * pt_r
            ax2.text(float(np.clip(X_pca[i,0]+dx2, -BOUND, BOUND)),
                     float(np.clip(X_pca[i,1]+dy2, -BOUND, BOUND)),
                     lbl, fontsize=9, fontweight="bold",
                     ha="center", va="center", clip_on=True, zorder=6)

        # ── Pré-calcul flèches ────────────────────────────
        arrow_data = []
        for rank, idx in enumerate(display_idx):
            rank_score = loading_strength[idx] / load_max_val
            alen = ARROW_RADIUS * (0.45 + 0.55 * rank_score)   # longueur proportionnelle
            lx   = load_dir[idx, 0] * alen
            ly   = load_dir[idx, 1] * alen
            norm_l = np.sqrt(lx**2 + ly**2) + 1e-6
            tx = float(np.clip(lx + (lx/norm_l)*offset, -BOUND, BOUND))
            ty = float(np.clip(ly + (ly/norm_l)*offset, -BOUND, BOUND))

            name   = mol_names[idx]
            is_ann = not name.startswith("mz")

            if name.startswith("[BL]"):
                c = "darkgreen";  lw = 4;   lbl = name.replace("[BL] ","");     ab = 1.0
            elif name.startswith("[GNPS]"):
                c = "darkred";    lw = 3.5; lbl = name.replace("[GNPS] ","");   ab = 0.95
            elif name.startswith("[SIRIUS]"):
                c = "darkblue";   lw = 3.5; lbl = name.replace("[SIRIUS] ",""); ab = 0.95
            elif name.startswith("[CLASS]"):
                c = "darkorange"; lw = 3;   lbl = name.replace("[CLASS] ","");  ab = 0.95
            elif name.startswith("[CANDIDAT]"):
                c = "#006400";    lw = 3.5; lbl = "★ " + name.replace("[CANDIDAT] ",""); ab = 0.97
            else:
                c = "#888888";    lw = 1.8; lbl = name; ab = 0.55

            arrow_data.append({
                "lx": lx, "ly": ly, "tx": tx, "ty": ty,
                "color": c, "lw": lw, "is_ann": is_ann,
                "label": lbl[:18]+"…" if len(lbl)>18 else lbl,
                "alpha_box": ab,
            })

        # ── Déconfliction verticale labels ───────────────
        MIN_SEP = BOUND * 0.14
        def deconflict(group, direction):
            group.sort(key=lambda d: d["ty"] * direction)
            for k in range(1, len(group)):
                prev, curr = group[k-1], group[k]
                if abs(curr["tx"] - prev["tx"]) < LIM * 0.40:
                    if abs(curr["ty"] - prev["ty"]) < MIN_SEP:
                        curr["ty"] = float(np.clip(
                            prev["ty"] + direction * MIN_SEP, -BOUND, BOUND))
        deconflict([d for d in arrow_data if d["ty"] >= 0], +1)
        deconflict([d for d in arrow_data if d["ty"] <  0], -1)

        # ── Tracé flèches ────────────────────────────────
        for d in arrow_data:
            lx, ly, tx, ty = d["lx"], d["ly"], d["tx"], d["ty"]

            ax2.annotate("", xy=(lx, ly), xytext=(0, 0),
                arrowprops=dict(
                    arrowstyle="->", color=d["color"], lw=d["lw"],
                    mutation_scale=24 if d["is_ann"] else 15,
                    alpha=1.0 if d["is_ann"] else 0.55
                ), clip_on=True)

            # Ligne pointillée label → pointe de flèche
            dist = np.sqrt((tx-lx)**2 + (ty-ly)**2)
            if dist > LIM * 0.06:
                ax2.plot([lx, tx], [ly, ty],
                         color=d["color"], lw=0.5,
                         alpha=0.30, linestyle=':', clip_on=True)

            ax2.text(tx, ty, d["label"],
                fontsize=7 if d["is_ann"] else 6,
                color=d["color"],
                ha="left"   if lx >= 0 else "right",
                va="bottom" if ly >= 0 else "top",
                alpha=1.0 if d["is_ann"] else 0.80,
                clip_on=True, zorder=10,
                bbox=dict(boxstyle="round,pad=0.25", fc="white",
                          alpha=d["alpha_box"], ec=d["color"], linewidth=0.8))

        # ── Cercle + axes + légende ───────────────────────
        ax2.add_patch(plt.Circle((0,0), ARROW_RADIUS,
                                  color='lightgray', fill=False,
                                  linestyle='--', linewidth=1))
        ax2.set_aspect('equal', adjustable='box')
        ax2.set_xlim(-LIM, LIM)
        ax2.set_ylim(-LIM, LIM)

        legend_sources = [
            plt.Line2D([0],[0], color='darkgreen',  lw=4,   label='BL — Biblio locale'),
            plt.Line2D([0],[0], color='darkred',    lw=3.5, label='GNPS'),
            plt.Line2D([0],[0], color='darkblue',   lw=3.5, label='SIRIUS'),
            plt.Line2D([0],[0], color='darkorange', lw=3,   label='CANOPUS'),
            plt.Line2D([0],[0], color='#006400',    lw=3.5, label='★ Validé cosinus'),
            plt.Line2D([0],[0], color='#888888',    lw=2,   alpha=0.7,
                       label=f'mz/rt inconnu (top {n_unk_show})'),
        ]
        ax2.legend(handles=legend_sources, title="Source",
                   fontsize=8, loc="lower left", framealpha=0.9)
        ax2.set_xlabel(f"PC1 ({pc1_var:.1f}%)", fontsize=12)
        ax2.set_ylabel(f"PC2 ({pc2_var:.1f}%)", fontsize=12)
        ax2.set_title(f"Biplot PCA — Métabolites discriminants {title_suffix}",
                      fontsize=12, fontweight="bold", pad=12)
        ax2.grid(True, alpha=0.3)
        ax2.axhline(0, color='gray', linewidth=0.5)
        ax2.axvline(0, color='gray', linewidth=0.5)

        plt.tight_layout(rect=[0, 0, 1, 0.97])
        plt.show()

        self.log(f"✅ PCA — PC1:{pc1_var:.1f}% PC2:{pc2_var:.1f}% | "
                 f"Variance totale:{pc1_var+pc2_var:.1f}%")
        self.log(f"   Molécules utilisées : {N_TOP} (top variance sur {n_features})")

    # ─────────────────────────────────────────────────
    # AUTRES FONCTIONS (inchangées)
    # ─────────────────────────────────────────────────

    # ─────────────────────────────────────────────────
    # ✅ RECHERCHE PAR PLAGE DE MASSE
    # ─────────────────────────────────────────────────


    # ─────────────────────────────────────────────────
    # TABLE ADDUCTS ESI — delta masse à ajouter à la masse neutre
    # ─────────────────────────────────────────────────
    ADDUCT_DELTAS = {
        "[M+H]+"      :  1.007276,
        "[M-H]-"      : -1.007276,
        "[M+Na]+"     : 22.989218,
        "[M+K]+"      : 38.963158,
        "[M+NH4]+"    : 18.034164,
        "[M+2H]2+"    :  1.007276,   # charge 2 → mz = (M + 2*1.007276) / 2
        "[M-2H]2-"    : -1.007276,   # charge 2 → mz = (M - 2*1.007276) / 2
        "[M+H-H2O]+"  : -17.003289,  # 1.007276 - 18.010565
        "[M+Cl]-"     : 34.969402,
        "[M+HCOO]-"   : 44.997655,
    }

    ADDUCT_CHARGES = {
        "[M+H]+"      : 1,
        "[M-H]-"      : 1,
        "[M+Na]+"     : 1,
        "[M+K]+"      : 1,
        "[M+NH4]+"    : 1,
        "[M+2H]2+"    : 2,
        "[M-2H]2-"    : 2,
        "[M+H-H2O]+"  : 1,
        "[M+Cl]-"     : 1,
        "[M+HCOO]-"   : 1,
    }

    # ─────────────────────────────────────────────────
    # ✅ BASE DE MOLÉCULES CONNUES POUR RECHERCHE BATCH
    # Chaque entrée : (nom, masse_neutre, classe, activite, rt_min, rt_max, adducts_prioritaires)
    # rt_min/rt_max = None si pas de filtre RT
    # adducts_prioritaires = None → tous les adducts
    # ─────────────────────────────────────────────────
    KNOWN_MOLECULES =KNOWN_MOLECULES
    # KNOWN_MOLECULES = [
    #     # ── ACTINORHODINES ──────────────────────────────────────────────
    #     ("Actinorhodine (monomere)",     634.1373, "Polyketide",      "Antibiotique Gram+",           None, None, ["[M+H]+","[M-H]-","[M+Na]+"]),
    #     ("Actinorhodine (dimere)",       1267.2673,"Polyketide",      "Antibiotique Gram+",           None, None, ["[M+H]+","[M-H]-","[M+2H]2+"]),
    #     ("gamma-Actinorhodine",          616.1267, "Polyketide",      "Antibiotique Gram+",           None, None, ["[M+H]+","[M-H]-","[M+Na]+"]),
    #     ("Aloesaponarin II",             254.0579, "Polyketide",      "Antibiotique / colorant",      None, None, ["[M+H]+","[M-H]-"]),
    #     ("Dihydrogranaticin",            526.1218, "Polyketide",      "Antibiotique",                 None, None, ["[M+H]+","[M-H]-"]),
    #     # ── DESFERRIOXAMINES / SIDÉROPHORES ────────────────────────────
    #     ("Desferrioxamine B",            560.3534, "Siderophore",     "Chelateur Fe3+ / antibio indirect", 0.5, 5.0, ["[M+H]+","[M+Na]+"]),
    #     ("Desferrioxamine E (nocardamine)",600.3454,"Siderophore",    "Chelateur Fe3+ / antibio indirect", 0.5, 5.0, ["[M+H]+","[M+Na]+"]),
    #     ("Desferrioxamine G1",           534.2984, "Siderophore",     "Chelateur Fe3+",               0.5, 5.0, ["[M+H]+","[M+Na]+"]),
    #     ("Desferridanoxamine",           508.2828, "Siderophore",     "Chelateur Fe3+",               0.5, 5.0, ["[M+H]+","[M+Na]+"]),
    #     ("Desferrioxamine D1",           602.3610, "Siderophore",     "Chelateur Fe3+",               0.5, 5.0, ["[M+H]+","[M+Na]+"]),
    #     ("Coelichelin",                  565.2708, "Siderophore NRP", "Chelateur Fe3+",               0.5, 5.0, ["[M+H]+","[M+Na]+"]),
    #     # ── PRODIGININES ────────────────────────────────────────────────
    #     ("Undecylprodiginine",           392.2948, "Prodiginine",     "Antibio / anticancer",         5.0, 15.0,["[M+H]+"]),
    #     ("Streptorubin B",               658.5029, "Prodiginine",     "Antibio / anticancer",         5.0, 15.0,["[M+H]+"]),
    #     ("Methylstreptorubin B",         672.5186, "Prodiginine",     "Antibio / anticancer",         5.0, 15.0,["[M+H]+"]),
    #     ("Butylcycloheptylprodiginine",  448.3574, "Prodiginine",     "Antibio / anticancer",         5.0, 15.0,["[M+H]+"]),
    #     # ── ECTOINE / COMPATIBLE SOLUTES ────────────────────────────────
    #     ("Ectoine",                      142.0742, "Tetrahydropyrimidine","Osmoprotectant",           0.1, 3.0, ["[M+H]+"]),
    #     ("Hydroxyectoine",               158.0691, "Tetrahydropyrimidine","Osmoprotectant",           0.1, 3.0, ["[M+H]+"]),
    #     # ── TERPENOIDES / HOPANOIDES ────────────────────────────────────
    #     ("2-Methylisoborneol",           168.1514, "Terpene",         "Odeur / biocontrol",           3.0, 12.0,["[M+H]+","[M+H-H2O]+"]),
    #     ("Geosmine",                     182.1671, "Terpene",         "Odeur / biocontrol",           4.0, 12.0,["[M+H]+","[M+H-H2O]+"]),
    #     ("Albaflavenone",                218.1307, "Sesquiterpene",   "Antibio / antifongique",       5.0, 12.0,["[M+H]+"]),
    #     ("Epi-isozizaene",               204.1514, "Sesquiterpene",   "Precurseur albaflavenone",     5.0, 12.0,["[M+H]+"]),
    #     # ── ANTIBIOTIQUES CLASSIQUES ────────────────────────────────────
    #     ("Streptomycine",                581.2675, "Aminoglycoside",  "Antibio large spectre",        0.5, 4.0, ["[M+H]+","[M+2H]2+"]),
    #     ("Kanamycine A",                 484.2381, "Aminoglycoside",  "Antibio large spectre",        0.5, 4.0, ["[M+H]+"]),
    #     ("Neomycine B",                  614.3123, "Aminoglycoside",  "Antibio topique",              0.5, 4.0, ["[M+H]+","[M+2H]2+"]),
    #     ("Tetracycline",                 444.1533, "Tetracycline",    "Antibio large spectre",        1.0, 5.0, ["[M+H]+","[M+Na]+"]),
    #     ("Oxytétracycline",              460.1482, "Tetracycline",    "Antibio large spectre",        1.0, 5.0, ["[M+H]+","[M+Na]+"]),
    #     ("Chlortétracycline",            478.1143, "Tetracycline",    "Antibio large spectre",        1.0, 5.0, ["[M+H]+","[M+Na]+"]),
    #     # ── POLYENES / ANTIFONGIQUES ────────────────────────────────────
    #     ("Nystatin A1",                  925.5035, "Polyene macrolide","Antifongique",                1.0, 8.0, ["[M+H]+","[M+Na]+"]),
    #     ("Amphotericine B",              923.4878, "Polyene macrolide","Antifongique",                1.0, 8.0, ["[M+H]+","[M+Na]+"]),
    #     ("Filipin III",                  653.4242, "Polyene macrolide","Antifongique",                5.0, 12.0,["[M+H]+","[M+Na]+"]),
    #     ("Natamycine (pimaricine)",       665.3175, "Polyene macrolide","Antifongique alimentaire",   2.0, 8.0, ["[M+H]+","[M+Na]+"]),
    #     # ── NRP / LIPOPEPTIDES ──────────────────────────────────────────
    #     ("Leupeptine",                   426.2944, "Tripeptide aldehyde","Inhibiteur protease",       1.0, 5.0, ["[M+H]+"]),
    #     ("Chymostatin A",                607.3093, "Tetrapeptide",    "Inhibiteur chymotrypsine",     2.0, 8.0, ["[M+H]+"]),
    #     ("Antipain",                     604.3445, "Tetrapeptide",    "Inhibiteur serine/cysteine protease",2.0, 8.0,["[M+H]+"]),
    #     ("Elastatinal",                  510.2785, "Tetrapeptide",    "Inhibiteur elastase",          2.0, 8.0, ["[M+H]+"]),
    #     ("Bialaphos",                    323.1222, "Tripeptide",      "Herbicide / antibio",          0.5, 4.0, ["[M+H]+"]),
    #     ("Cepafungin I",                 430.2215, "Lipopeptide",     "Antifongique",                 3.0, 10.0,["[M+H]+"]),
    #     # ── PHENAZINES ──────────────────────────────────────────────────
    #     ("Phenazine-1-carboxylate",      224.0586, "Phenazine",       "Antibio / biocontrol",         3.0, 10.0,["[M+H]+","[M-H]-"]),
    #     ("Phenazine-1-carboxamide",      223.0745, "Phenazine",       "Antibio / biocontrol",         3.0, 10.0,["[M+H]+","[M-H]-"]),
    #     ("1-Hydroxyphenazine",           196.0637, "Phenazine",       "Antibio",                      3.0, 10.0,["[M+H]+","[M-H]-"]),
    #     ("2-Hydroxyphenazine",           196.0637, "Phenazine",       "Antibio",                      3.0, 10.0,["[M+H]+","[M-H]-"]),
    #     ("Pyocyanine",                   210.0793, "Phenazine",       "Antibio / virulence",          3.0, 10.0,["[M+H]+"]),
    #     # ── QUINOLONES ──────────────────────────────────────────────────
    #     ("HQNO (2-Heptyl-4-HQ N-oxide)", 259.1572, "Quinolone",      "Inhibiteur chaine respiratoire", 5.0, 12.0,["[M+H]+"]),
    #     ("2-Heptyl-4-quinolone",         243.1623, "Quinolone",       "Antibio",                      5.0, 12.0,["[M+H]+"]),
    #     # ── ALKYLRESORCINOLS ────────────────────────────────────────────
    #     ("Alkylresorcinol C15",          278.2246, "Phenol lipidique","Antibio / antifongique",       6.0, 13.0,["[M+H]+","[M-H]-"]),
    #     ("Alkylresorcinol C17",          306.2559, "Phenol lipidique","Antibio / antifongique",       6.0, 13.0,["[M+H]+","[M-H]-"]),
    #     ("Alkylresorcinol C19",          334.2872, "Phenol lipidique","Antibio / antifongique",       6.0, 13.0,["[M+H]+","[M-H]-"]),
    #     # ── NUCLEOSIDES MODIFIES ────────────────────────────────────────
    #     ("Tuberactinomycine B",          684.2836, "Nucleoside peptide","Antibio (M. tuberculosis)", 0.5, 4.0, ["[M+H]+"]),
    #     ("Nikkomycine X",                495.1752, "Nucleoside peptide","Antifongique (chitine synth.)",0.5, 4.0,["[M+H]+"]),
    #     ("Nikkomycine Z",                494.1804, "Nucleoside peptide","Antifongique (chitine synth.)",0.5, 4.0,["[M+H]+"]),
    #     ("Puromycine",                   471.2230, "Aminonucleoside", "Antibio (inhib. traduction)", 1.0, 6.0, ["[M+H]+"]),
    #     # ── AUTRES BIOACTIFS ────────────────────────────────────────────
    #     ("Myriocin (ISP-1)",             401.2778, "Sphinganine analogue","Antifongique / immunosupp.",5.0,12.0,["[M+H]+"]),
    #     ("Fosfomycine",                  138.0082, "Phosphonate",     "Antibio (inhib. cell wall)",   0.1, 2.0, ["[M+H]+","[M-H]-"]),
    #     ("Kirromycine",                  769.4398, "Polyketide",      "Antibio (EF-Tu)",              3.0, 10.0,["[M+H]+"]),
    #     ("Nigericine",                   724.4762, "Ionophore polyether","Antibio / antiparasitaire", 6.0, 13.0,["[M+H]+","[M+Na]+"]),
    #     ("Monensin A",                   670.4292, "Ionophore polyether","Antibio / coccidiostatique",6.0,13.0,["[M+Na]+","[M+K]+"]),
    #     # ("Lasalocid A",               590.3663, "Ionophore polyether","Antibio / coccidiostatique",6.0,13.0,["[M+Na]+","[M+K]+"]),
    #     ("NRP inconnu 613 Da",           590.3663, "Ionophore polyether","Antibio / coccidiostatique",6.0,13.0,["[M+Na]+","[M+K]+"]),
    #     ("Valinomycine",                 1110.6312,"Cyclodepsipeptide","Ionophore K+ / antibio",      5.0, 12.0,["[M+H]+","[M+Na]+","[M+2H]2+"]),
    #     ("Diprotin A (Ile-Pro-Ile)",     341.2319, "Tripeptide",      "Inhibiteur DPP-IV",            1.0, 5.0, ["[M+H]+"]),
    #     # ── ANTIFONGIQUES POLYKETIDES ───────────────────────────────────
    #     ("Griseofulvine",                352.0714, "Polyketide",      "Antifongique",                 4.0, 11.0,["[M+H]+","[M+Na]+"]),
    #     ("Cycloheximide",                281.1627, "Glutarimide",     "Inhibiteur synthese proteique",3.0, 10.0,["[M+H]+","[M+Na]+"]),
    #     # ── MACROLIDES ──────────────────────────────────────────────────
    #     ("Erythromycine A",              733.4639, "Macrolide",       "Antibio large spectre",        6.0, 11.0,["[M+H]+","[M+Na]+"]),
    #     ("Rapamycine (sirolimus)",       913.5554, "Macrolide",       "Immunosupp. / antifongique",   6.0, 13.0,["[M+H]+","[M+Na]+"]),
    #     ("FK506 (tacrolimus)",           803.4820, "Macrolide",       "Immunosuppresseur",            5.0, 12.0,["[M+H]+","[M+Na]+"]),
    #     ("Milbemycine A3",               528.3189, "Macrolide",       "Antiparasitaire",              6.0, 13.0,["[M+H]+","[M+Na]+"]),

    #     # ══════════════════════════════════════════════════════════════
    #     # AJOUT v28 — MÉTABOLITES OSMAC / ARTICLE SCIENTIFIQUE
    #     # ══════════════════════════════════════════════════════════════

    #     # ── ACTINORHODINES complémentaires ──────────────────────────
    #     ("Actinorhodine (dimere)",       1267.2673,"Polyketide",      "Antibiotique Gram+",           None,None,["[M+H]+","[M-H]-","[M+2H]2+","[M+Na]+"]),
    #     ("gamma-Actinorhodine",          616.1267, "Polyketide",      "Antibiotique Gram+ (forme acide)",4.0,8.0,["[M+H]+","[M-H]-","[M+Na]+"]),
    #     ("Aloesaponarin II",             270.0528, "Polyketide",      "Précurseur actinorhodine",     3.0, 8.0, ["[M+H]+","[M-H]-"]),

    #     # ── METHYLENOMYCINES — antibiotiques cyclopentanone ─────────
    #     ("Methylenomycine A",            154.0630, "Cyclopentanone",  "Antibiotique Gram+",           3.0, 8.0, ["[M+H]+","[M-H]-"]),
    #     ("Methylenomycine C",            138.0681, "Cyclopentanone",  "Précurseur methylenomycine A", 3.0, 8.0, ["[M+H]+","[M-H]-"]),

    #     # ── CDA — lipopeptide calcium-dépendant S. coelicolor ───────
    #     ("CDA1a (Calcium-Dependent Antibiotic)",1536.6370,"Lipodepsipeptide","Antibiotique Gram+ Ca2+-dep.",1.0,6.0,["[M+H]+","[M+2H]2+","[M+Na]+"]),
    #     ("CDA2a",                        1520.6421,"Lipodepsipeptide","Antibiotique Gram+ Ca2+-dep.", 1.0, 6.0, ["[M+H]+","[M+2H]2+","[M+Na]+"]),

    #     # ── GERMICIDINS — inhibiteurs germination (type III PKS) ────
    #     ("Germicidin A",                 196.1100, "Pyranone PKS-III","Inhibiteur germination spores",4.0, 9.0, ["[M+H]+","[M-H]-"]),
    #     ("Germicidin B",                 182.0943, "Pyranone PKS-III","Inhibiteur germination spores",4.0, 9.0, ["[M+H]+","[M-H]-"]),
    #     ("Germicidin C",                 168.0786, "Pyranone PKS-III","Inhibiteur germination spores",4.0, 9.0, ["[M+H]+","[M-H]-"]),

    #     # ── COELIMYCIN (cluster Cpk) ─────────────────────────────────
    #     ("Coelimycin P1",                332.1104, "Polyketide Cpk",  "Antibiotique / signalisation", 3.0, 9.0, ["[M+H]+","[M-H]-"]),

    #     # ── SIDÉROPHORES SUPPLÉMENTAIRES ─────────────────────────────
    #     ("Enterobactin",                 669.1442, "Siderophore catécholate","Chélateur Fe3+ fort",  1.0, 5.0, ["[M+H]+","[M-H]-"]),
    #     ("Pyochelin",                    324.0602, "Siderophore thiazoline","Chélateur Fe3+",        3.0, 8.0, ["[M+H]+","[M-H]-"]),
    #     ("Desferrioxamine E-Fe",         652.2815, "Siderophore-Fe",  "Complexe Fe3+ de DFO-E",     1.0, 5.0, ["[M+H]+","[M+Na]+"]),

    #     # ── ANGUCYCLINES — classe OSMAC majeure ──────────────────────
    #     ("Aquayamycin",                  388.0689, "Angucycline",     "Antibio / anticancer",        4.0, 10.0, ["[M+H]+","[M-H]-"]),
    #     ("Rabelomycin",                  344.0896, "Angucycline",     "Antibio / anticancer",        4.0, 10.0, ["[M+H]+","[M-H]-"]),
    #     ("Urdamycin A",                  808.3170, "Angucycline glycoside","Antibio / anticancer",   4.0, 11.0, ["[M+H]+","[M+Na]+"]),
    #     ("Mayamycin A",                  417.1074, "Angucycline",     "Anticancer TNBC",             4.0, 10.0, ["[M+H]+","[M-H]-"]),
    #     ("Landomycin A",                 1007.3332,"Angucycline",     "Antibio / anticancer",        4.0, 11.0, ["[M+H]+","[M+Na]+"]),

    #     # ── SURUGAMIDES — octapeptides OSMAC (inhibiteurs cathepsine) ─
    #     ("Surugamide A",                 837.4486, "Cyclooctapeptide NRP","Inhibiteur cathepsine B",  2.0, 7.0, ["[M+H]+","[M+Na]+"]),
    #     ("Surugamide B",                 879.4956, "Cyclooctapeptide NRP","Inhibiteur cathepsine B",  2.0, 7.0, ["[M+H]+","[M+Na]+"]),
    #     ("Surugamide C",                 865.4800, "Cyclooctapeptide NRP","Inhibiteur cathepsine B",  2.0, 7.0, ["[M+H]+","[M+Na]+"]),
    #     ("Surugamide E",                 851.4643, "Cyclooctapeptide NRP","Inhibiteur cathepsine B",  2.0, 7.0, ["[M+H]+","[M+Na]+"]),

    #     # ── DIKETOPIPERAZINES (DKP) — très fréquents OSMAC ───────────
    #     ("cyclo(Phe-Pro)",               244.1212, "Diketopiperazine", "Antibio / quorum sensing",    3.0, 8.0, ["[M+H]+","[M-H]-"]),
    #     ("cyclo(Leu-Pro)",               210.1368, "Diketopiperazine", "Antibio / signal",            3.0, 8.0, ["[M+H]+","[M-H]-"]),
    #     ("cyclo(Trp-Pro)",               283.1320, "Diketopiperazine", "Antibio / antifongique",      3.0, 8.0, ["[M+H]+","[M-H]-"]),
    #     ("cyclo(Phe-Phe)",               294.1368, "Diketopiperazine", "Antibio",                     3.0, 9.0, ["[M+H]+","[M-H]-"]),
    #     ("cyclo(Val-Pro)",               196.1212, "Diketopiperazine", "Inhibiteur germination",      3.0, 8.0, ["[M+H]+","[M-H]-"]),
    #     ("cyclo(Ile-Pro)",               210.1368, "Diketopiperazine", "Antibio / signal",            3.0, 8.0, ["[M+H]+","[M-H]-"]),
    #     ("cyclo(Trp-Trp)",               370.1429, "Diketopiperazine", "Antifongique",                4.0, 9.0, ["[M+H]+","[M-H]-"]),

    #     # ── PHÉNAZINES supplémentaires ────────────────────────────────
    #     ("Phenazine-1-carboxamide",      223.0745, "Phenazine",       "Antibio / biocontrol",        4.0, 10.0, ["[M+H]+","[M-H]-"]),
    #     ("1-Hydroxyphenazine",           196.0637, "Phenazine",       "Antibio",                     4.0, 10.0, ["[M+H]+","[M-H]-"]),
    #     ("Streptophenazine A",           327.2169, "Streptophenazine","Antibio / antifongique",      4.0, 10.0, ["[M+H]+","[M-H]-"]),
    #     ("Streptophenazine O",           355.2482, "Streptophenazine","Antibio / antifongique",      5.0, 11.0, ["[M+H]+","[M-H]-"]),
    #     ("Saphénazine",                  456.1800, "Phenazine glycoside","Antibio / anticancer",     3.0, 9.0,  ["[M+H]+","[M-H]-"]),

    #     # ── POLYÈNES antifongiques supplémentaires ───────────────────
    #     ("Candicidin D",                 1109.5868,"Polyene macrolide","Antifongique large spectre",  2.0, 8.0, ["[M+H]+","[M+Na]+"]),
    #     ("Rimocidin",                    751.4030, "Polyene macrolide","Antifongique",                3.0, 9.0, ["[M+H]+","[M+Na]+"]),

    #     # ── INHIBITEURS ENZYMATIQUES ──────────────────────────────────
    #     ("Staurosporine",                466.2005, "Indolocarbazole",  "Inhibiteur PKC / anticancer", 4.0, 10.0, ["[M+H]+"]),
    #     ("Rebeccamycine",                566.0779, "Indolocarbazole",  "Inhibiteur topoisomérase I",  4.0, 10.0, ["[M+H]+","[M-H]-"]),
    #     ("Acarbose",                     645.2480, "Pseudo-tetrasaccharide","Inhibiteur alpha-glucosidase",0.3,2.5,["[M+H]+","[M+Na]+"]),
    #     ("Validamycine A",               497.2108, "Aminocyclitol",    "Antifongique phytopathogènes",0.3, 2.5, ["[M+H]+","[M+Na]+"]),
    #     ("Platensimycine",               441.2302, "Diterpene",        "Antibio (FabF / FabH)",       4.0, 10.0, ["[M+H]+","[M-H]-"]),
    #     ("Epothilone A",                 493.2498, "Polyketide",       "Anticancer (microtubules)",   4.0, 11.0, ["[M+H]+","[M+Na]+"]),

    #     # ── GAMMA-BUTYROLACTONES — régulateurs OSMAC ─────────────────
    #     ("SCB1 (GBL S. coelicolor)",     283.1909, "GBL autoregulateur","Régulateur antibiotiques",  3.0, 9.0, ["[M+H]+","[M-H]-"]),
    #     ("SCB2",                         297.2066, "GBL autoregulateur","Régulateur antibiotiques",  3.0, 9.0, ["[M+H]+","[M-H]-"]),
    #     ("A-factor (S. griseus)",        268.2402, "GBL autoregulateur","Déclencheur streptomycine", 3.0, 9.0, ["[M+H]+","[M-H]-"]),

    #     # ── INDOLES / SIGNALISATION ───────────────────────────────────
    #     ("Indole-3-acetic acid (IAA)",   175.0633, "Indole",           "Auxine / signal / antibio",  2.0, 7.0, ["[M+H]+","[M-H]-"]),
    #     ("Skatole (3-methylindole)",     131.0735, "Indole",           "Signal / antifongique faible",4.0,9.0, ["[M+H]+"]),
    #     ("Tryptamine",                   160.1000, "Indoleamine",      "Précurseur alcaloïdes",       2.0, 7.0, ["[M+H]+"]),

    #     # ── BIOSURFACTANTS ────────────────────────────────────────────
    #     ("Surfactine A",                 1035.6831,"Lipodepsipeptide", "Biosurfactant / antibio (Firmicutes)",     3.0, 10.0, ["[M+H]+","[M+Na]+","[M+2H]2+"]),
    #     ("Iturine A",                    1042.5447,"Lipopeptide cyclique","Antifongique puissant (Firmicutes)",    2.0, 8.0,  ["[M+H]+","[M+Na]+","[M+2H]2+"]),
    #     ("Fengycine A",                  1462.7959,"Lipodepsipeptide", "Antifongique / antibactérien (Firmicutes)",3.0, 9.0,  ["[M+H]+","[M+2H]2+","[M+3H]3+"]),
    #     # ══════════════════════════════════════════════════════════════
    #     # AJOUT — METABOLITES SPECIFIQUES FIRMICUTES (Bacillus, Staphylococcus,
    #     # Paenibacillus). Masses calculees a partir de formules verifiees
    #     # (PubChem/ChEBI/Wikipedia) - voir audit du 2026.
    #     # ══════════════════════════════════════════════════════════════
    #     # ("Bacillibactine",               882.2556, "Siderophore catecholate","Chelateur Fe3+ (Bacillus)",   1.0, 5.0, ["[M+H]+","[M-H]-","[M+Na]+"]),
    #     # ("Bacilysine",                   270.1216, "Dipeptide antibiotique", "Antibio Gram+/antifongique (Bacillus)", 0.3, 3.0, ["[M+H]+","[M-H]-"]),
    #     # ("Mycosubtiline",                1183.6111,"Lipopeptide (iturine)",  "Antifongique puissant (Bacillus)", 3.0, 10.0, ["[M+H]+","[M+2H]2+","[M+Na]+"]),
    #     # ("Bacillomycine D",              988.4866, "Lipopeptide (iturine)",  "Antifongique (Bacillus)",     3.0, 10.0, ["[M+H]+","[M+2H]2+","[M+Na]+"]),
    #     # ("Difficidine",                  544.2954, "Polyketide phosphore",   "Antibactérien large spectre (Bacillus)", 2.0, 8.0, ["[M+H]+","[M-H]-"]),
    #     # ("Macrolactine A",               402.2406, "Polyketide macrolactone","Antimicrobien / anticancer (Bacillus)", 3.0, 9.0, ["[M+H]+","[M-H]-","[M+Na]+"]),
    #     # ("Paenibacterine",               1604.1004,"Lipopeptide",            "Antibio large spectre (Paenibacillus)", 3.0, 10.0, ["[M+H]+","[M+2H]2+"]),
    #     # ("Bacitracine A",                 1421.7489,"Dodecapeptide cyclique",  "Antibio Gram+ (paroi cellulaire, Bacillus)", 2.0, 8.0, ["[M+H]+","[M+2H]2+","[M+Na]+"]),
    #     # ("Amicoumacine A",                410.2053, "Dihydroisocoumarine",     "Antibactérien/antifongique/anti-inflammatoire (Bacillus pumilus)", 1.0, 6.0, ["[M+H]+","[M-H]-"]),
    #     # ("Zwittermicine A",               396.1969, "Aminopolyol",             "Antibactérien large spectre (Bacillus cereus/thuringiensis)", 0.2, 3.0, ["[M+H]+","[M-H]-"]),
    #     # ("Mersacidine",                   1824.7820,"Lantibiotique",           "Antibio Gram+ (paroi cellulaire, Bacillus)", 2.0, 8.0, ["[M+2H]2+","[M+3H]3+"]),
    #     # ("Kurstakine (isoforme C11)",      877.5009, "Lipoheptapeptide",        "Biomarqueur B. thuringiensis / antifongique", 3.0, 10.0, ["[M+H]+","[M+Na]+","[M+K]+"]),
        

    #     # ── MACROLIDE IMMUNOSUPPRESSEUR ───────────────────────────────
    #     ("Ascomycine (FK520)",           809.5254, "Macrolide",        "Immunosuppresseur / antifong.",5.0,12.0, ["[M+H]+","[M+Na]+"]),

    #     # ── ALKYLRESORCINOLS homologues ────────────────────────────────
    #     ("Alkylresorcinol C13",          250.1933, "Phenol lipidique", "Antibio / antifongique",      5.0, 12.0, ["[M+H]+","[M-H]-"]),
    #     ("Alkylresorcinol C19",          334.2872, "Phenol lipidique", "Antibio / antifongique",      7.0, 14.0, ["[M+H]+","[M-H]-"]),
    #     ("Alkylresorcinol C21",          362.3185, "Phenol lipidique", "Antibio / antifongique",      8.0, 14.0, ["[M+H]+","[M-H]-"]),

    #     # ── PRODIGININES homologues ────────────────────────────────────
    #     ("Undecylprodiginine",           392.2948, "Prodiginine",      "Antibio / anticancer",        6.0, 13.0, ["[M+H]+"]),
    #     ("Methylstreptorubin B",         672.5186, "Prodiginine",      "Antibio / anticancer",        6.0, 13.0, ["[M+H]+"]),
    #     ("Butylcycloheptylprodiginine",  448.3574, "Prodiginine",      "Antibio / anticancer",        6.0, 13.0, ["[M+H]+"]),
    # ]
    

    @staticmethod
    def _feat_rank(f):
        """Classement d'une feature : niveau de confiance d'abord, intensité ensuite."""
        order = {1: 4, 2: 3, 3: 2, 4: 1, 0: 0}
        return (order.get(f.get("MSI_level", 0), 0), f.get("Intensite_max", 0))

    def load_standard_rt(self, path=None):
        """Charge un CSV (colonnes : bl_name, rt_std) = RT mesuré de chaque
        standard avec la méthode LC de la séquence. Sert au niveau 1."""
        if path is None:
            path = filedialog.askopenfilename(
                filetypes=[("CSV", "*.csv"), ("Tous", "*.*")],
                title="CSV des RT des standards (colonnes : bl_name, rt_std)")
        if not path:
            return
        try:
            s = pd.read_csv(path, sep=None, engine="python")
            s.columns = [str(c).strip().lower() for c in s.columns]
            self.std_rt = {_norm_name(n): float(r)
                           for n, r in zip(s["bl_name"], s["rt_std"])}
            self.log(f"✅ RT des standards chargés : {len(self.std_rt)} "
                     f"(tolérance ±{RT_TOL} min)")
        except Exception as e:
            self.log(f"❌ CSV des standards : {e}")

    def assign_msi(self, clean, ann_src, mz_only, err_ppm, rt_obs, mol_name):
        """Règle MSI unique.
        1 : match BL (standard) + masse <= PPM_MAX + RT du standard à ±RT_TOL
        2 : match BL (RT non vérifié) ou GNPS, masse <= PPM_MAX, même composé
        3 : uniquement via MSI3_MANUAL (décision manuelle)
        0 : candidat masse/RT, non annoté (à ne pas publier comme annotation)"""
        if err_ppm > PPM_MAX + 1e-9:
            return 0, f"Non retenu (> {PPM_MAX:g} ppm)"
        same = (not mz_only) and _same_compound(clean, mol_name)
        if same and ann_src == "BL":
            rt_std = getattr(self, "std_rt", {}).get(_norm_name(_clean_ann(clean)))
            if rt_std is not None and abs(rt_obs - rt_std) <= RT_TOL:
                return 1, "MSI-1 ✅ Standard (masse + RT + MS/MS)"
            return 2, "MSI-2 ✅ Match standard BL (RT non vérifié)"
        if same and ann_src == "GNPS":
            return 2, "MSI-2 ✅ Match GNPS"
        nm = _norm_name(mol_name)
        for _k, _just in MSI3_MANUAL.items():
            if _norm_name(_k) in nm:
                return 3, f"MSI-3 🟡 {_just}"
        return 0, "Candidat masse/RT (non annoté)"

    def calc_mz(self, neutral_mass, adduct):
        """Calcule le mz théorique pour un adduct donné."""
        delta  = self.ADDUCT_DELTAS.get(adduct, 1.007276)
        charge = self.ADDUCT_CHARGES.get(adduct, 1)
        if charge == 2:
            return (neutral_mass + 2 * abs(delta)) / 2
        return neutral_mass + delta

    def batch_search_known_molecules(self):
        """
        ✅ RECHERCHE BATCH — toutes les molécules connues de KNOWN_MOLECULES
        en une seule passe dans le fichier CX.

        Pour chaque molécule :
          - Calcule tous les adducts prioritaires
          - Cherche dans le dataset avec tolérance ppm configurée
          - Filtre RT si défini dans la base
          - Affiche résumé + exporte Excel complet

        Résultats triés par : trouvé en premier, puis intensité max.
        """
        if self.df is None:
            self.log("⚠️ Aucun fichier chargé"); return

        try:
            ppm = max(float(self.ppm_tol.get()), 0.1)
        except ValueError:
            ppm = PPM_MAX
        ppm = min(ppm, PPM_MAX)   # le criblage ne dépasse jamais 5 ppm

        # ── Filtrage souche sélectionnée ────────────────────────
        strain = self.selected_strain.get()
        df, cols = self.filtered_df()

        if not cols:
            self.log(f"⚠️ Aucune colonne pour la souche {strain}"); return

        if self.search_text.get().strip():
            self.log("⚠️ Le champ 'Recherche molécule' est rempli : le batch ne porte que sur les features dont le nom le contient")

        df = df.copy()
        for c in cols:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)

        # ✅ CORRECTION : ne garder que les features avec signal
        # dans les colonnes de la souche sélectionnée uniquement
        # (cols est déjà filtré par filtered_df selon la souche)
        df = df[df[cols].max(axis=1) > 0].copy()

        df["mz_num"] = pd.to_numeric(
            df.get("mz", pd.Series(dtype=float)), errors="coerce")
        df["rt_num"] = pd.to_numeric(
            df.get("rt", pd.Series(dtype=float)), errors="coerce")

        milieux = [self.get_milieu(c) for c in cols]

        self.text.delete("1.0", "end")
        self.text.insert("end",
            "🔬 RECHERCHE BATCH — MOLÉCULES CONNUES\n"
            + "=" * 55 + "\n"
            + f"  Tolérance    : {ppm:.1f} ppm\n"
            + f"  Seuils       : intensité >= {float(self.intensity_threshold.get()):.0f} | score >= {float(self.score_threshold.get()):.0f}\n"
            + f"  Dataset      : {len(df)} features actives\n"
            + f"  Souche       : {strain}\n"
            + f"  Colonnes     : {len(cols)} milieux\n"
            + f"  Molécules    : {len(self.KNOWN_MOLECULES)} dans la base interne\n"
            + "=" * 55 + "\n\n"
        )

        rows_export   = []   # toutes les features trouvées → Excel détaillé
        summary_found = []   # résumé molécules trouvées → Excel résumé
        n_found       = 0

        for (mol_name, neutral_mass, mol_class, activity,
             rt_lo_db, rt_hi_db, adducts_prio) in self.KNOWN_MOLECULES:

            adducts = adducts_prio if adducts_prio else list(self.ADDUCT_DELTAS.keys())
            if POSITIVE_ONLY:
                adducts = [a for a in adducts if a.endswith("+")]
            use_rt  = (rt_lo_db is not None and rt_hi_db is not None)

            best_feature  = None   # meilleure feature toutes adducts confondues
            all_features  = []     # toutes features trouvées pour cette molécule

            for adduct in adducts:
                mz_th  = self.calc_mz(neutral_mass, adduct)
                tol_da = mz_th * ppm / 1e6
                mask   = ((df["mz_num"] >= mz_th - tol_da) &
                          (df["mz_num"] <= mz_th + tol_da))
                if use_rt:
                    mask = mask & (df["rt_num"] >= rt_lo_db) & (df["rt_num"] <= rt_hi_db)

                df_f = df[mask].copy()
                if len(df_f) == 0:
                    continue
                df_f["_mx"] = df_f[cols].max(axis=1)
                df_f = df_f.sort_values("_mx", ascending=False)

                for _, row in df_f.iterrows():
                    try:    mz_v = float(row["mz_num"])
                    except: mz_v = 0.0
                    try:    rt_v = float(row.get("rt", 0))
                    except: rt_v = 0.0

                    ann_name, ann_src = self.get_mol_name_source(row)
                    clean   = (ann_name
                               .replace("[BL] ","").replace("[GNPS] ","")
                               .replace("[SIRIUS] ","").replace("[CLASS] ",""))
                    ints    = {self.get_milieu(c): float(row[c]) for c in cols}
                    mx_val  = max(ints.values()) if ints else 0
                    mx_mil  = max(ints, key=ints.get) if ints else "—"
                    det     = [m for m, v in ints.items() if v > 0]
                    n_mil   = len(det)
                    spec    = ("Specifique"  if n_mil == 1 else
                               "Semi-spec"  if n_mil <= 2 else "Ubiquitaire")
                    formula = str(row.get("Sirius_molecularFormula",
                                  row.get("molecular_formula", "—")))
                    if formula in ["nan", "", "None"]: formula = "—"
                    err_ppm = abs(mz_v - mz_th) / mz_th * 1e6 if mz_th > 0 else 0

                    # ── Niveau MSI : règle unique (voir assign_msi) ──
                    mz_only   = clean.startswith("mz") and "_rt" in clean
                    msi_level, msi_label = self.assign_msi(
                        clean, ann_src, mz_only, err_ppm, rt_v, mol_name)
                    msi_color = "TROUVEE_ANNOT" if msi_level in (1, 2) else "TROUVEE_MASS"

                    feat = {
                        "Molecule_cible":  mol_name,
                        "Classe":          mol_class,
                        "Activite":        activity,
                        "Masse_neutre_th": round(neutral_mass, 4),
                        "Adduct":          adduct,
                        "mz_theo":         round(mz_th, 4),
                        "mz_obs":          round(mz_v, 4),
                        "Erreur_ppm":      round(err_ppm, 2),
                        "RT_obs":          round(rt_v, 2),
                        "RT_attendu":      (f"{rt_lo_db:.1f}–{rt_hi_db:.1f}" if use_rt else "libre"),
                        "Annotation_CX":   clean,
                        "Source_CX":       ann_src,
                        "Formule":         formula,
                        "Milieu_max":      mx_mil,
                        "Intensite_max":   round(mx_val, 0),
                        "Nb_milieux":      n_mil,
                        "Milieux":         ", ".join(det),
                        "Specificite":     spec,
                        "feature_id":      self._get_feature_id(row),
                        "Molecule":        mol_name,
                        "MSI_level":       msi_level,
                        "MSI_label":       msi_label,
                    }
                    for m in sorted(set(milieux)):
                        feat[f"Int_{m}"] = round(ints.get(m, 0), 0)

                    all_features.append(feat)

                    if best_feature is None or mx_val > best_feature["Intensite_max"]:
                        best_feature = feat

            if all_features and REQUIRE_PROTONATED and not any(
                    f["Adduct"] in PROTON_ADDUCTS for f in all_features):
                self.log(f"  ✗ {mol_name} : adduit Na/K seul, sans ion protoné → non retenu")
                all_features = []
            if all_features:
                # Les aires restent celles du pic principal (feature la plus intense).
                # Le niveau vient des annotations portées par CE pic (RT à ±RT_PEAK_TOL).
                _same = [f for f in all_features
                         if abs(f["RT_obs"] - best_feature["RT_obs"]) <= RT_PEAK_TOL]
                _top = max(_same, key=self._feat_rank)
                if self._feat_rank(_top)[0] > self._feat_rank(best_feature)[0]:
                    for _k in ("MSI_level", "MSI_label", "Source_CX", "Annotation_CX"):
                        best_feature[_k] = _top[_k]
                _other = [f for f in all_features
                          if abs(f["RT_obs"] - best_feature["RT_obs"]) > RT_PEAK_TOL
                          and f["MSI_level"] in (1, 2)]
                if _other and best_feature["MSI_level"] not in (1, 2):
                    _o = max(_other, key=lambda f: f["Intensite_max"])
                    self.log(f"  ⚠ {mol_name} : annotation sur un AUTRE pic (RT {_o['RT_obs']:.2f} min, "
                             f"aire {_o['Intensite_max']:.0f}) ; pic principal RT "
                             f"{best_feature['RT_obs']:.2f} min, aire {best_feature['Intensite_max']:.0f}, "
                             f"non annoté")
            if all_features:
                n_found += 1
                rows_export.extend(all_features)
                summary_found.append({
                    "✓":            "TROUVEE",
                    "Molecule":     mol_name,
                    "Classe":       mol_class,
                    "Activite":     activity,
                    "Masse_neutre": round(neutral_mass, 4),
                    "Meilleur_adduct": best_feature["Adduct"],
                    "mz_obs":       best_feature["mz_obs"],
                    "Erreur_ppm":   best_feature["Erreur_ppm"],
                    "RT_obs":       best_feature["RT_obs"],
                    "Milieu_max":   best_feature["Milieu_max"],
                    "Intensite_max":best_feature["Intensite_max"],
                    "Nb_milieux":   best_feature["Nb_milieux"],
                    "Specificite":  best_feature["Specificite"],
                    "Annotation_CX":best_feature["Annotation_CX"],
                    "Source_CX":    best_feature.get("Source_CX","—"),
                    "MSI_level":    best_feature.get("MSI_level", 4),
                    "MSI_label":    best_feature.get("MSI_label", "MSI-4"),
                    "feature_id":   best_feature.get("feature_id","—"),
                    "N_features":   len(all_features),
                })

                # ── Affichage dans le log ──
                bar_len = min(int(best_feature["Intensite_max"] / 5000), 25)
                bar_str = "█" * bar_len
                msi_lbl = best_feature.get("MSI_label", "MSI-? inconnu")
                ann_cx  = best_feature["Annotation_CX"]
                mz_only = ann_cx.startswith("mz") and "_rt" in ann_cx

                # Icône annotation
                if not mz_only and best_feature.get("Source_CX","") in ("BL","GNPS","SIRIUS"):
                    ann_icon = "🟢"  # annoté bibliothèque
                elif not mz_only and ann_cx not in ("—",""):
                    ann_icon = "🟡"  # annotation partielle
                else:
                    ann_icon = "⚪"  # masse seule, non annoté

                self.text.insert("end",
                    f"✅ {mol_name}\n"
                    f"   Classe    : {mol_class} | {activity}\n"
                    f"   Masse th. : {neutral_mass:.4f} Da\n"
                    f"   Meilleur  : mz={best_feature['mz_obs']:.4f} "
                    f"[{best_feature['Adduct']}] "
                    f"err={best_feature['Erreur_ppm']:.1f} ppm  "
                    f"RT={best_feature['RT_obs']:.2f} min\n"
                    f"   Intensité : {best_feature['Intensite_max']:.0f}  "
                    f"[{bar_str}]  → {best_feature['Milieu_max']}\n"
                    f"   Spéc.     : {best_feature['Specificite']} "
                    f"({best_feature['Nb_milieux']} milieu(x))\n"
                    f"   Confiance : {msi_lbl}\n"
                    f"   Annot. CX : {ann_icon} {ann_cx[:55]}"
                    f"  [src: {best_feature.get('Source_CX','?')}]\n"
                    f"   Adducts   : {len(all_features)} feature(s) trouvée(s)\n"
                    + "─" * 55 + "\n"
                )
            else:
                summary_found.append({
                    "✓":            "ABSENTE",
                    "Molecule":     mol_name,
                    "Classe":       mol_class,
                    "Activite":     activity,
                    "Masse_neutre": round(neutral_mass, 4),
                    "Meilleur_adduct": "—",
                    "mz_obs":       0,
                    "Erreur_ppm":   None,
                    "RT_obs":       None,
                    "Milieu_max":   "—",
                    "Intensite_max": 0,
                    "Nb_milieux":   0,
                    "Specificite":  "—",
                    "Annotation_CX":"—",
                    "N_features":   0,
                })

        # ── Résumé final ──
        n_absent  = len(self.KNOWN_MOLECULES) - n_found
        # Compter par niveau MSI
        msi_counts = {0:0, 1:0, 2:0, 3:0, 4:0}
        for r in summary_found:
            if r["✓"] == "TROUVEE":
                lvl = r.get("MSI_level", 4)
                msi_counts[lvl] = msi_counts.get(lvl, 0) + 1

        self.text.insert("end",
            "\n" + "=" * 55 + "\n"
            + f"  RÉSUMÉ BATCH\n"
            + "=" * 55 + "\n"
            + f"  Molécules cherchées  : {len(self.KNOWN_MOLECULES)}\n"
            + f"  ✅ TROUVÉES          : {n_found}\n"
            + f"     ⭐ MSI-1 (standard BL + RT) : {msi_counts.get(1,0)}\n"
            + f"     🟢 MSI-2 (match bibliothèque) : {msi_counts.get(2,0)}\n"
            + f"     🟡 MSI-3 (manuel : réseau/fragments) : {msi_counts.get(3,0)}\n"
            + f"     ⚪ Candidats non annotés : {msi_counts.get(0,0)}  (masse/RT seuls, non publiables)\n"
            + f"  ❌ ABSENTES          : {n_absent}\n"
            + f"  Features exportées   : {len(rows_export)}\n\n"
            + "  ℹ️  Niveaux 1 et 2 = annotations ; le niveau 3 se décide à la main (réseau / fragments)\n"
        )

        # Liste courte des trouvées, triée par intensité
        found_sorted = sorted(
            [r for r in summary_found if r["✓"] == "TROUVEE"],
            key=lambda r: r["Intensite_max"], reverse=True
        )
        self.text.insert("end", "  Classement par intensité :\n")
        for i, r in enumerate(found_sorted, 1):
            self.text.insert("end",
                f"  {i:2d}. {r['Molecule']:<35s} "
                f"mz={r['mz_obs']:.4f} | "
                f"RT={r['RT_obs']:.2f} min | "
                f"Intens={r['Intensite_max']:.0f} | "
                f"{r['Milieu_max']} | {r['Specificite']}\n"
            )

        self.log(f"✅ Batch terminé : {n_found}/{len(self.KNOWN_MOLECULES)} trouvées")

        if not rows_export:
            self.log("⚠️ Aucune molécule connue trouvée dans ce dataset")
            return

        # ── Sauvegarde pour heatmap/ACP et tableau MSI ─────────────────
        self._batch_rows_export = rows_export
        self._batch_found       = found_sorted   # ← pour le picker spectres

        best_rows = {}
        for feat in rows_export:
            mol    = feat["Molecule_cible"]
            intens = feat["Intensite_max"]
            if mol not in best_rows or intens > best_rows[mol]["Intensite_max"]:
                best_rows[mol] = feat

        milieu_cols = sorted({k for f in rows_export
                              for k in f if k.startswith("Int_")})
        known_rows  = []
        for mol, feat in best_rows.items():
            row = {"mol": f"{mol}\n({feat['Classe']})", "MSI_level": feat.get("MSI_level", 0)}
            for mc in milieu_cols:
                row[mc] = feat.get(mc, 0)
            known_rows.append(row)

        if known_rows:
            self.known_df   = pd.DataFrame(known_rows)
            self.known_cols = milieu_cols
            self.log(f"✅ {len(known_rows)} molécules connues → Heatmap & ACP disponibles")

        # ── Affichage automatique des spectres si MGF chargé ───────────
        if hasattr(self, "mgf_spectra") and self.mgf_spectra:
            self.log("\n🔬 MGF détecté → affichage automatique des spectres...")
            self._batch_show_spectra(best_rows)
        else:
            self.log("\nℹ️  Chargez un fichier MGF pour afficher les spectres automatiquement")
            self.log("   Bouton : 📥 Charger fichier MGF / MSP")

        # ── Export Excel ──
        path = filedialog.asksaveasfilename(
            defaultextension=".xlsx",
            filetypes=[("Excel", "*.xlsx"), ("CSV", "*.csv")],
            title="Batch — Export résultats molécules connues"
        )
        if not path: return

        summary_df = pd.DataFrame(summary_found).sort_values(
            ["✓", "Intensite_max"], ascending=[True, False])
        details_df = pd.DataFrame(rows_export).sort_values(
            "Intensite_max", ascending=False)

        if path.endswith(".xlsx"):
            with pd.ExcelWriter(path, engine="openpyxl") as writer:
                summary_df.to_excel(writer, sheet_name="Résumé_batch",      index=False)
                details_df.to_excel(writer, sheet_name="Détails_features",  index=False)
                found_df = details_df[details_df["Intensite_max"] > 0]
                if len(found_df) > 0:
                    found_df.to_excel(writer, sheet_name="Trouvées_intensité", index=False)
                spec_df = details_df[details_df["Specificite"].isin(
                    ["Specifique","Semi-spec"])]
                if len(spec_df) > 0:
                    spec_df.to_excel(writer, sheet_name="Spécifiques", index=False)
                for cls in sorted(details_df["Classe"].unique()):
                    sub = details_df[details_df["Classe"] == cls]
                    sub.to_excel(writer, sheet_name=cls[:31], index=False)
            self.log(f"✅ Export Excel : {path}")
        elif path.endswith(".csv"):
            details_df.to_csv(path, index=False, sep=";")
            self.log(f"✅ Export CSV : {path}")

    # ─────────────────────────────────────────────────────────────────
    # ✅ BATCH → SPECTRES AUTOMATIQUES
    # ─────────────────────────────────────────────────────────────────

    def _batch_show_spectra(self, best_rows: dict):
        """
        Appelé automatiquement après le BATCH si un MGF est chargé.
        Pour chaque molécule trouvée → cherche son spectre par m/z+RT
        → affiche une grille (3 colonnes, max 12 par figure).
        Titre de chaque spectre = nom cible + classe + activité.
        """
        spectra_to_plot = []

        for mol_name, feat in best_rows.items():
            mz = feat.get("mz_obs", 0)
            rt = feat.get("RT_obs",  0)
            if mz == 0:
                continue
            sp = self._find_spectrum(mz, rt, feature_id=feat.get("feature_id"))
            if sp is None:
                self.log(f"  ✗ Pas de spectre MGF : {mol_name} | m/z={mz:.4f}")
                continue
            spectra_to_plot.append({
                "name":       mol_name,
                "classe":     feat.get("Classe", ""),
                "activite":   feat.get("Activite", ""),
                "mz":         mz,
                "rt":         rt,
                "peaks":      sp.get("peaks", []),
                "scan_id":    sp.get("scan_id", "?"),
                "max_signal": feat.get("Intensite_max", 0),
                "formula":    feat.get("Formule", ""),
                "milieu_max": feat.get("Milieu_max", ""),
                "npc_class":  feat.get("Classe", ""),
            })

        if not spectra_to_plot:
            self.log("⚠️ Aucun spectre trouvé dans le MGF pour les molécules BATCH")
            return

        self.log(f"🔬 {len(spectra_to_plot)} spectres trouvés → affichage en grille")

        batch = 12
        for b in range(0, len(spectra_to_plot), batch):
            subset = spectra_to_plot[b:b + batch]
            n      = len(subset)
            ncols  = min(3, n)
            nrows  = (n + ncols - 1) // ncols

            fig, axes = plt.subplots(
                nrows, ncols,
                figsize=(ncols * 5.8, nrows * 4.0),
                squeeze=False
            )
            fig.suptitle(
                f"Spectres MS/MS — Molécules BATCH trouvées "
                f"(groupe {b // batch + 1}/{(len(spectra_to_plot)-1)//batch + 1})",
                fontsize=12, fontweight="bold"
            )

            for idx, sp_data in enumerate(subset):
                ax    = axes[idx // ncols][idx % ncols]
                peaks = sp_data["peaks"]

                if not peaks:
                    ax.text(0.5, 0.5, "Pas de pics MS/MS",
                            ha="center", va="center",
                            transform=ax.transAxes, fontsize=9, color="gray")
                    ax.set_title(sp_data["name"], fontsize=8)
                    continue

                mz_arr  = np.array([p[0] for p in peaks])
                int_arr = np.array([p[1] for p in peaks])
                if int_arr.max() > 0:
                    int_arr = int_arr / int_arr.max() * 100.0

                colors = ["#c0392b" if i >= 75 else
                          "#e67e22" if i >= 25 else
                          "#3498db" for i in int_arr]
                ax.vlines(mz_arr, 0, int_arr, colors=colors, linewidth=1.1)
                ax.axhline(0, color="black", linewidth=0.5)

                # Top 6 fragments annotés + perte de neutres
                top_idx = np.argsort(int_arr)[-6:][::-1]
                prec    = sp_data["mz"]
                for i in top_idx:
                    loss     = prec - mz_arr[i]
                    loss_str = f"\n−{loss:.0f}" if 1 < loss < prec * 0.95 else ""
                    ax.annotate(
                        f"{mz_arr[i]:.1f}{loss_str}",
                        xy=(mz_arr[i], int_arr[i]),
                        xytext=(0, 4), textcoords="offset points",
                        fontsize=6, ha="center", color="#1a1a2e",
                        fontweight="bold" if int_arr[i] >= 75 else "normal"
                    )

                ax.axvline(prec, color="#27ae60", linewidth=1.2,
                           linestyle="--", alpha=0.75,
                           label=f"[M] {prec:.3f}")
                ax.set_xlim(max(0, mz_arr.min() - 25), mz_arr.max() + 25)
                ax.set_ylim(-8, 118)
                ax.set_xlabel("m/z", fontsize=7)
                ax.set_ylabel("Int. rel. (%)", fontsize=7)
                ax.tick_params(labelsize=6)
                ax.legend(fontsize=6, loc="upper right")

                # Titre enrichi : nom cible / classe / milieu max
                title = (
                    f"{sp_data['name']}\n"
                    f"[{sp_data['classe']}]  m/z={prec:.4f}  RT={sp_data['rt']:.2f} min\n"
                    f"Milieu max: {sp_data['milieu_max']}  |  {len(peaks)} fragments"
                )
                ax.set_title(title, fontsize=7, pad=3,
                             color="#1a3a6e", fontweight="bold")

            for idx in range(len(subset), nrows * ncols):
                axes[idx // ncols][idx % ncols].set_visible(False)

            plt.tight_layout()
            plt.show()

        self.log(f"✅ Spectres BATCH affichés : {len(spectra_to_plot)}")

    # ─────────────────────────────────────────────────────────────────
    # ✅ RÉSEAU MOLÉCULAIRE — Chargement edges + GraphML
    # ─────────────────────────────────────────────────────────────────

    def load_network(self):
        """Fenêtre de sélection persistante : les deux fichiers sont obligatoires."""
        import tkinter as tk
        from tkinter import messagebox

        win = tk.Toplevel(self)
        win.title("Charger le réseau moléculaire")
        win.geometry("650x250")
        win.resizable(False, False)
        win.transient(self)
        win.grab_set()

        tk.Label(win, text="Fichier edges CSV (obligatoire)",
                 font=("Helvetica", 10, "bold")).grid(row=0, column=0, sticky="w", padx=12, pady=(16, 2))
        edges_var = tk.StringVar(value="")
        tk.Entry(win, textvariable=edges_var, width=66).grid(row=1, column=0, padx=12)
        tk.Button(win, text="Parcourir", command=lambda: edges_var.set(
            filedialog.askopenfilename(filetypes=[("CSV", "*.csv"), ("Tous", "*.*")], title="Edges CSV")
        )).grid(row=1, column=1, padx=6)

        tk.Label(win, text="Fichier GraphML (obligatoire)",
                 font=("Helvetica", 10, "bold")).grid(row=2, column=0, sticky="w", padx=12, pady=(14, 2))
        gml_var = tk.StringVar(value="")
        tk.Entry(win, textvariable=gml_var, width=66).grid(row=3, column=0, padx=12)
        tk.Button(win, text="Parcourir", command=lambda: gml_var.set(
            filedialog.askopenfilename(filetypes=[("GraphML", "*.graphml"), ("Tous", "*.*")], title="GraphML réseau")
        )).grid(row=3, column=1, padx=6)

        def do_load():
            ep, gp = edges_var.get().strip(), gml_var.get().strip()
            if not ep or not gp:
                messagebox.showwarning("Fichiers manquants",
                    "Veuillez sélectionner les deux fichiers : edges CSV et GraphML.", parent=win)
                return
            if not ep.lower().endswith(".csv") or not gp.lower().endswith((".graphml", ".xml")):
                messagebox.showwarning("Format incorrect", "Choisissez un CSV pour edges et un GraphML pour le réseau.", parent=win)
                return
            win.grab_release()
            win.destroy()
            self._load_network_files(ep, gp)

        buttons = tk.Frame(win)
        buttons.grid(row=4, column=0, columnspan=2, pady=18)
        tk.Button(buttons, text="✅ OK — Charger les deux fichiers", command=do_load,
                  bg="#1a6b3c", fg="white", font=("Helvetica", 10, "bold"), padx=12, pady=6).pack(side="left", padx=6)
        tk.Button(buttons, text="Annuler", command=lambda: (win.grab_release(), win.destroy())).pack(side="left", padx=6)
        win.protocol("WM_DELETE_WINDOW", lambda: (win.grab_release(), win.destroy()))
        win.wait_window()

    def _load_network_files(self, edges_path: str, graphml_path: str):
        """Parse edges CSV et/ou GraphML et construit le graphe en mémoire."""
        self.net_edges  = {}   # {node_id: set(neighbor_ids)}
        self.net_nodes  = {}   # {node_id: dict(mz, rt, name, ...)}
        loaded = []

        # ── Edges CSV ──────────────────────────────────────────────
        if edges_path:
            try:
                df_e = pd.read_csv(edges_path, sep=None, engine="python")
                # Colonnes possibles : CLUSTERID1/CLUSTERID2 ou node1/node2
                c1 = next((c for c in df_e.columns
                            if c.upper() in ("CLUSTERID1","NODE1","SOURCE","ID1")),
                           df_e.columns[0])
                c2 = next((c for c in df_e.columns
                            if c.upper() in ("CLUSTERID2","NODE2","TARGET","ID2")),
                           df_e.columns[1])
                for _, row in df_e.iterrows():
                    n1 = str(row[c1])
                    n2 = str(row[c2])
                    self.net_edges.setdefault(n1, set()).add(n2)
                    self.net_edges.setdefault(n2, set()).add(n1)
                loaded.append(f"edges CSV : {len(df_e)} connexions")
                self.log(f"✅ Edges chargés : {len(df_e)} lignes | "
                         f"colonnes détectées : {c1} → {c2}")
            except Exception as e:
                self.log(f"❌ Edges CSV : {e}")

        # ── GraphML ────────────────────────────────────────────────
        if graphml_path:
            try:
                import xml.etree.ElementTree as ET

                tree = ET.parse(graphml_path)
                root = tree.getroot()

                # ── Détecter le namespace automatiquement ──────────
                # Le tag ressemble à "{http://graphml.graphdrawing.org/graphml}graphml"
                # ou juste "graphml" si pas de namespace
                tag = root.tag
                if "}" in tag:
                    ns_uri = tag.split("}")[0].lstrip("{")
                    ns     = {"g": ns_uri}
                    pfx    = "g:"
                else:
                    ns  = {}
                    pfx = ""

                self.log(f"   GraphML namespace : '{ns.get('g','aucun')}'")
                self.log(f"   Tag racine        : {tag}")

                # ── Diagnostic : compter les éléments ──────────────
                def find_all(parent, tag_name):
                    """Cherche avec ou sans namespace."""
                    if ns:
                        res = parent.findall(f"g:{tag_name}", ns)
                        if not res:  # fallback sans namespace
                            res = parent.findall(tag_name)
                    else:
                        res = parent.findall(tag_name)
                        if not res and ns:
                            res = parent.findall(f"g:{tag_name}", ns)
                    return res

                # ── Clés d'attributs ───────────────────────────────
                key_map = {}
                # Chercher les <key> directement sous root
                for key in (find_all(root, "key") or []):
                    kid  = key.get("id", "")
                    name = key.get("attr.name", kid)
                    key_map[kid] = name

                self.log(f"   Clés d'attributs  : {len(key_map)}  "
                         f"ex: {list(key_map.values())[:5]}")

                # ── Trouver le(s) graph(s) ─────────────────────────
                graphs = find_all(root, "graph")
                # Si pas trouvé directement, chercher récursivement
                if not graphs:
                    graphs = list(root.iter("{"+ns.get("g","")+"}"+"graph"
                                           if ns else "graph"))
                if not graphs:
                    # Dernier recours : root lui-même si c'est un graph
                    graphs = [root]

                self.log(f"   Graphs trouvés    : {len(graphs)}")

                n_nodes = 0; n_edges_gml = 0

                for graph in graphs:
                    # ── Nœuds ──────────────────────────────────────
                    nodes = find_all(graph, "node")
                    if not nodes:
                        # Chercher avec le namespace complet
                        ns_full = "{" + ns_uri + "}" if "}" in tag else ""
                        nodes = list(graph.iter(f"{ns_full}node"))

                    for node in nodes:
                        nid  = node.get("id", "")
                        if not nid:
                            continue
                        data = {}
                        for d in (find_all(node, "data") or []):
                            k = key_map.get(d.get("key",""), d.get("key",""))
                            data[k] = d.text or ""

                        # Normaliser m/z et RT
                        mz = 0.0; rt = 0.0
                        for k, v in data.items():
                            if not v or v in ("", "null", "nan"):
                                continue
                            kl = k.lower()
                            # m/z
                            if any(x in kl for x in ("precursormz","precursor_mz",
                                                      "pepmass","moverz","m/z")):
                                try: mz = float(v); break
                                except: pass
                            elif kl in ("mz","mass","precursor"):
                                try: mz = float(v)
                                except: pass
                            # RT
                            if any(x in kl for x in ("rtinseconds","rt_in_sec",
                                                      "retention_time_sec")):
                                try:
                                    rt = float(v) / 60.0  # → minutes
                                except: pass
                            elif any(x in kl for x in ("rt","rtinminutes",
                                                        "retention_time")):
                                try:
                                    rt_v = float(v)
                                    rt   = rt_v / 60.0 if rt_v > 200 else rt_v
                                except: pass

                        data["_mz"] = mz
                        data["_rt"] = rt
                        self.net_nodes[nid] = data
                        n_nodes += 1

                    # ── Edges dans le GraphML ───────────────────────
                    edges = find_all(graph, "edge")
                    if not edges:
                        ns_full = "{" + ns_uri + "}" if "}" in tag else ""
                        edges = list(graph.iter(f"{ns_full}edge"))

                    for edge in edges:
                        s = edge.get("source", "")
                        t = edge.get("target", "")
                        if s and t:
                            self.net_edges.setdefault(s, set()).add(t)
                            self.net_edges.setdefault(t, set()).add(s)
                            n_edges_gml += 1

                # ── Diagnostic post-parse ───────────────────────────
                self.log(f"   Nœuds parsés      : {n_nodes}")
                self.log(f"   Edges GraphML     : {n_edges_gml}")

                if n_nodes == 0:
                    # Analyse de la structure pour aider au débogage
                    self.log("⚠️  0 nœuds trouvés — analyse de la structure XML :")
                    children = list(root)[:8]
                    for child in children:
                        self.log(f"   Enfant root : <{child.tag}> "
                                 f"attrs={dict(list(child.attrib.items())[:3])}")
                    # Compter tous les éléments
                    all_tags = {}
                    for elem in root.iter():
                        t = elem.tag.split("}")[-1] if "}" in elem.tag else elem.tag
                        all_tags[t] = all_tags.get(t, 0) + 1
                    self.log(f"   Tous les tags XML : {dict(list(all_tags.items())[:10])}")

                    # Essai de récupération : chercher TOUS les éléments 'node'
                    all_nodes = list(root.iter())
                    node_elems = [e for e in all_nodes
                                  if e.tag.split("}")[-1] == "node"]
                    self.log(f"   Éléments 'node' (iter complet) : {len(node_elems)}")

                    if node_elems:
                        self.log("   → Récupération forcée des nœuds...")
                        for node in node_elems:
                            nid = node.get("id","")
                            if not nid: continue
                            data = {"_mz":0.0, "_rt":0.0}
                            for d in node.iter():
                                if d.tag.split("}")[-1] == "data":
                                    k = key_map.get(d.get("key",""), d.get("key",""))
                                    data[k] = d.text or ""
                            # Normaliser m/z/rt
                            for k, v in data.items():
                                if not v: continue
                                kl = k.lower()
                                if "precursormz" in kl or "precursor_mz" in kl:
                                    try: data["_mz"] = float(v)
                                    except: pass
                                if "rtinseconds" in kl:
                                    try: data["_rt"] = float(v)/60.0
                                    except: pass
                                elif kl in ("rt","rtinminutes"):
                                    try:
                                        rv = float(v)
                                        data["_rt"] = rv/60 if rv > 200 else rv
                                    except: pass
                            self.net_nodes[nid] = data
                            n_nodes += 1
                        self.log(f"   ✅ Récupération : {n_nodes} nœuds")

                # Vérifier que les IDs des nœuds correspondent aux edges CSV
                if self.net_nodes and hasattr(self, "net_edges"):
                    edge_ids   = set(self.net_edges.keys())
                    node_ids   = set(self.net_nodes.keys())
                    overlap    = len(edge_ids & node_ids)
                    self.log(f"   Correspondance IDs edges↔nœuds : "
                             f"{overlap}/{len(edge_ids)} edges ont un nœud GraphML")
                    if overlap == 0 and edge_ids and node_ids:
                        # Montrer des exemples pour diagnostic
                        sample_e = list(edge_ids)[:3]
                        sample_n = list(node_ids)[:3]
                        self.log(f"   ⚠️  IDs edges CSV : {sample_e}")
                        self.log(f"   ⚠️  IDs nœuds GML : {sample_n}")
                        self.log("   → Les IDs ne correspondent pas entre edges CSV et GraphML")
                        self.log("   → Conseil : utilisez uniquement le GraphML (il contient déjà les edges)")

                loaded.append(f"GraphML : {n_nodes} nœuds, {n_edges_gml} edges")
                self.log(f"✅ GraphML chargé : {n_nodes} nœuds | {n_edges_gml} edges")

            except Exception as e:
                import traceback
                self.log(f"❌ GraphML erreur : {e}")
                self.log(f"   {traceback.format_exc().splitlines()[-1]}")

        if loaded:
            self.log("📡 Réseau moléculaire prêt : " + " | ".join(loaded))
        else:
            self.log("⚠️ Aucun fichier réseau chargé")

    # ─────────────────────────────────────────────────────────────────
    # ✅ PICKER BATCH + SPECTRES + VOISINS RÉSEAU
    # ─────────────────────────────────────────────────────────────────

    def show_batch_spectrum_picker(self):
        """
        Fenêtre popup : liste des molécules trouvées par le BATCH.
        Clic → affiche spectre MS/MS + voisins du réseau moléculaire.
        """
        if not hasattr(self, "_batch_found") or not self._batch_found:
            self.log("⚠️ Lancez d'abord '🧪 Recherche BATCH' puis chargez un MGF")
            return

        import tkinter as tk

        popup = tk.Toplevel(self)
        popup.title("🔬 Spectres BATCH + Voisins réseau")
        popup.geometry("1000x650")
        popup.resizable(True, True)

        # ── En-tête ──
        header = tk.Frame(popup, bg="#1a3a6e")
        header.pack(fill="x")
        tk.Label(
            header,
            text="  🧪 Molécules trouvées par BATCH — cliquez pour voir spectre + voisins réseau",
            bg="#1a3a6e", fg="white",
            font=("Helvetica", 11, "bold")
        ).pack(side="left", pady=8, padx=6)

        mgf_ok  = hasattr(self, "mgf_spectra") and bool(self.mgf_spectra)
        net_ok  = hasattr(self, "net_edges")   and bool(self.net_edges)
        status  = f"  MGF : {'✅' if mgf_ok else '✗ non chargé'}   "
        status += f"Réseau : {'✅' if net_ok else '✗ non chargé'}"
        tk.Label(header, text=status, bg="#1a3a6e", fg="#aed6f1",
                 font=("Helvetica", 9)).pack(side="right", padx=10)

        # ── Panneau gauche : liste molécules ──
        left_fr = tk.Frame(popup, width=370)
        left_fr.pack(side="left", fill="y", padx=(6, 0), pady=6)
        left_fr.pack_propagate(False)

        tk.Label(left_fr, text="Filtre :", font=("Helvetica", 9)).pack(
            anchor="w", pady=(4, 0))
        filt_var = tk.StringVar()
        tk.Entry(left_fr, textvariable=filt_var, width=38).pack(
            fill="x", padx=4, pady=2)

        sb = tk.Scrollbar(left_fr)
        sb.pack(side="right", fill="y")
        listbox = tk.Listbox(
            left_fr, yscrollcommand=sb.set,
            font=("Courier", 9),
            selectbackground="#1a6b3c", selectforeground="white",
            height=30, width=46
        )
        listbox.pack(fill="both", expand=True, padx=(0, 0))
        sb.config(command=listbox.yview)

        visible_idx = []

        def refresh(*_):
            kw = filt_var.get().lower()
            listbox.delete(0, "end")
            visible_idx.clear()
            for i, r in enumerate(self._batch_found):
                if kw and kw not in r["Molecule"].lower():
                    continue
                sp_icon = "🔬" if (mgf_ok and
                    self._find_spectrum(r.get("mz_obs",0),
                                        r.get("RT_obs",0)) is not None) else "·"
                net_icon = "📡" if (net_ok) else "·"
                label = (f"{sp_icon}{net_icon} {r['Molecule'][:30]:<30} "
                         f"Int={r['Intensite_max']:>9.0f}")
                listbox.insert("end", label)
                listbox.itemconfig("end",
                    bg="#d4edda" if sp_icon == "🔬" else "#fff3cd")
                visible_idx.append(i)

        filt_var.trace_add("write", refresh)
        refresh()

        # ── Panneau droit : résultats ──
        right_fr = tk.Frame(popup)
        right_fr.pack(side="right", fill="both", expand=True, padx=6, pady=6)

        info_text = tk.Text(
            right_fr,
            font=("Courier", 9),
            wrap="word", height=18,
            bg="#f8f9fa"
        )
        info_text.pack(fill="both", expand=True)

        btn_row = tk.Frame(right_fr)
        btn_row.pack(fill="x", pady=(4, 0))

        def show_selected(event=None):
            sel = listbox.curselection()
            if not sel:
                return
            r   = self._batch_found[visible_idx[sel[0]]]
            mz  = r.get("mz_obs", 0)
            rt  = r.get("RT_obs",  0)
            mol = r["Molecule"]
            fid = r.get("feature_id", None)

            info_text.delete("1.0", "end")
            info_text.insert("end",
                f"{'═'*55}\n"
                f"  {mol}\n"
                f"  Classe    : {r.get('Classe','?')}\n"
                f"  Activité  : {r.get('Activite','?')}\n"
                f"  m/z obs   : {mz:.4f}  |  RT : {rt:.2f} min\n"
                f"  Feature ID: {fid or '?'}\n"
                f"  Adduct    : {r.get('Meilleur_adduct','?')}\n"
                f"  Err. ppm  : {r.get('Erreur_ppm','?')}\n"
                f"  Milieu max: {r.get('Milieu_max','?')}  "
                f"(Int={r.get('Intensite_max',0):.0f})\n"
                f"  Spécif.   : {r.get('Specificite','?')}\n"
                f"  Annot. CX : {r.get('Annotation_CX','—')}\n"
                f"{'─'*55}\n"
            )

            # ── Voisins réseau ──
            if net_ok:
                neighbors = self._get_neighbors(mz, rt, feature_id=fid)
                if neighbors:
                    n_ann   = sum(1 for nb in neighbors if nb["annotation"] != "—")
                    n_unkn  = len(neighbors) - n_ann
                    info_text.insert("end",
                        f"\n📡 VOISINS RÉSEAU — {len(neighbors)} total  "
                        f"({n_ann} annotés  |  {n_unkn} inconnus)\n"
                        f"{'─'*55}\n"
                    )
                    for nb in neighbors[:25]:
                        ann     = nb.get("annotation", "—")
                        cls     = nb.get("class",      "—")
                        formula = nb.get("formula",    "—")
                        int_cx  = nb.get("int_cx",      0)
                        dmz     = nb.get("delta_mz",    0)
                        mz_nb   = nb.get("mz",          0)
                        rt_nb   = nb.get("rt",           0)

                        # Icône selon statut annotation
                        if ann != "—":
                            ico = "🟢"   # annoté
                        elif formula != "—":
                            ico = "🟡"   # formule connue seulement
                        else:
                            ico = "🔴"   # totalement inconnu

                        mz_str = f"{mz_nb:.4f}" if mz_nb > 0 else "?"
                        rt_str = f"{rt_nb:.2f}"  if rt_nb > 0 else "?"
                        dmz_str= f"{dmz:+.4f}"   if mz_nb > 0 else "?"
                        int_str= f"Int={int_cx:.0f}" if int_cx > 0 else "non détecté dans CX"

                        info_text.insert("end",
                            f"\n{ico} [{nb['node_id']}]  m/z={mz_str}  "
                            f"RT={rt_str}  Δmz={dmz_str}\n"
                        )
                        if ann != "—":
                            info_text.insert("end", f"   Annot  : {ann[:60]}\n")
                        if formula != "—":
                            info_text.insert("end", f"   Formule: {formula}\n")
                        if cls != "—":
                            info_text.insert("end", f"   Classe : {cls[:50]}\n")
                        info_text.insert("end", f"   Dataset: {int_str}\n")

                    if len(neighbors) > 25:
                        info_text.insert("end",
                            f"\n  ... et {len(neighbors)-25} voisins supplémentaires\n")

                    # ── Analyse structurale des Δmz ──
                    analysis = self.analyze_neighbors_by_family(mol, mz, neighbors)
                    if analysis:
                        info_text.insert("end", analysis)

                else:
                    info_text.insert("end",
                        f"\n📡 Aucun voisin trouvé — Feature ID={fid}\n"
                        f"   m/z={mz:.4f}  RT={rt:.2f}\n\n"
                        f"   Causes possibles :\n"
                        f"   • Ce nœud est isolé dans le réseau (cosinus < 0.7 avec tous)\n"
                        f"   • L'ID du nœud diffère entre GraphML et feature table\n"
                        f"   • Le GraphML n'est pas chargé (seulement edges CSV)\n"
                        f"   → Conseil : chargez le .graphml FBMN en plus des edges\n"
                    )
            else:
                info_text.insert("end",
                    "\n📡 Réseau non chargé\n"
                    "   → Bouton : 📡 Charger réseau (edges CSV + GraphML)\n"
                    "   Fichiers : edges_msannotation.csv + fbmn.graphml\n"
                )

        def show_spectrum_only(event=None):
            sel = listbox.curselection()
            if not sel: return
            r  = self._batch_found[visible_idx[sel[0]]]
            mz = r.get("mz_obs", 0)
            rt = r.get("RT_obs",  0)
            if not mgf_ok:
                self.log("⚠️ Chargez d'abord un fichier MGF"); return
            sp = self._find_spectrum(mz, rt, feature_id=r.get("feature_id"))
            if sp is None:
                self.log(f"⚠️ Pas de spectre pour {r['Molecule']} m/z={mz:.4f}")
                return
            sp_data = {
                "name":       r["Molecule"],
                "mz":         mz,
                "rt":         rt,
                "peaks":      sp.get("peaks", []),
                "scan_id":    sp.get("scan_id", "?"),
                "max_signal": r.get("Intensite_max", 0),
                "formula":    r.get("Formule", ""),
                "npc_class":  r.get("Classe", ""),
            }
            self._draw_single_spectrum(sp_data, large=True)

        listbox.bind("<ButtonRelease-1>", show_selected)
        listbox.bind("<Return>",          show_selected)

        tk.Button(btn_row, text="🔬 Spectre MS/MS",
                  command=show_spectrum_only,
                  bg="#1b4332", fg="white",
                  font=("Helvetica", 9, "bold"),
                  padx=10, pady=4).pack(side="left", padx=4)

        tk.Button(btn_row, text="Fermer",
                  command=popup.destroy,
                  padx=10, pady=4).pack(side="right", padx=4)

    def _get_neighbors(self, mz_target: float, rt_target: float,
                       ppm_tol: float = 15.0, rt_tol: float = 0.5,
                       feature_id: str = None) -> list:
        """
        Trouve le nœud réseau correspondant à (mz, rt) puis retourne
        ses voisins. 4 stratégies de matching en cascade :

        1. Feature ID = node ID (MZmine FBMN : le node ID = row ID)
        2. m/z + RT stricts (ppm_tol, rt_tol)
        3. m/z + RT relâchés (×3) — si RT mal converti ou décalage léger
        4. m/z seul (ppm_tol × 3) — si RT absent du GraphML

        Loggue un diagnostic complet si aucun nœud trouvé.
        """
        if not hasattr(self, "net_edges") or not self.net_edges:
            return []

        best_nid  = None
        best_dp   = float("inf")
        best_strat = 99

        # ── Stratégie 1 : Feature ID = node ID ──────────────────────
        # Dans GNPS FBMN, le node ID dans le GraphML = row ID MZmine
        if feature_id is not None:
            fid = str(feature_id).strip()
            # Test direct
            if fid in self.net_nodes:
                best_nid   = fid
                best_strat = 1
            elif fid in self.net_edges:
                best_nid   = fid
                best_strat = 1
            else:
                # Essayer avec padding ou format différent
                for nid in list(self.net_nodes.keys()) + list(self.net_edges.keys()):
                    if str(nid).strip() == fid:
                        best_nid   = nid
                        best_strat = 1
                        break

        # ── Stratégies 2–4 : par m/z ± RT ───────────────────────────
        if best_nid is None and self.net_nodes:
            for nid, data in self.net_nodes.items():
                mz_n = data.get("_mz", 0)
                rt_n = data.get("_rt", 0)
                if mz_n <= 0:
                    continue
                ppm = abs(mz_n - mz_target) / mz_target * 1e6

                # Stratégie 2 : strict
                if ppm <= ppm_tol and rt_target > 0 and rt_n > 0:
                    rt_err = abs(rt_n - rt_target)
                    if rt_err <= rt_tol:
                        dp = ppm + rt_err * 10
                        if dp < best_dp or best_strat > 2:
                            best_dp = dp; best_nid = nid; best_strat = 2
                        continue

                # Stratégie 3 : relâché
                if ppm <= ppm_tol * 3 and rt_target > 0 and rt_n > 0:
                    rt_err = abs(rt_n - rt_target)
                    if rt_err <= rt_tol * 3:
                        dp = ppm * 2 + rt_err * 5
                        if dp < best_dp or best_strat > 3:
                            best_dp = dp; best_nid = nid; best_strat = 3
                        continue

                # Stratégie 4 : m/z seul
                if ppm <= ppm_tol * 3:
                    dp = ppm
                    if dp < best_dp or best_strat > 4:
                        best_dp = dp; best_nid = nid; best_strat = 4

        # ── Stratégie 5 : edges CSV seulement (pas de GraphML) ───────
        # Dans ce cas net_nodes est vide, les IDs sont des strings
        if best_nid is None and self.net_edges and not self.net_nodes:
            fid = str(feature_id).strip() if feature_id else None
            if fid and fid in self.net_edges:
                best_nid   = fid
                best_strat = 5
            else:
                # Chercher par m/z arrondi dans l'ID si le format est "mz_rt"
                for candidate_mz_prec in [2, 1, 0]:
                    mz_str = str(round(mz_target, candidate_mz_prec))
                    for nid in self.net_edges:
                        if mz_str in str(nid):
                            best_nid   = nid
                            best_strat = 5
                            break
                    if best_nid:
                        break

        # ── Diagnostic si toujours rien ──────────────────────────────
        if best_nid is None:
            strat_labels = {1:"ID",2:"m/z+RT strict",3:"m/z+RT relâché",
                            4:"m/z seul",5:"edges CSV",99:"—"}
            self.log(f"  📡 Pas de nœud réseau pour m/z={mz_target:.4f} "
                     f"RT={rt_target:.2f} ID={feature_id}")
            # Montrer les 3 nœuds les plus proches pour diagnostic
            if self.net_nodes:
                candidates = []
                for nid, data in self.net_nodes.items():
                    mz_n = data.get("_mz", 0)
                    if mz_n <= 0: continue
                    ppm = abs(mz_n - mz_target) / mz_target * 1e6
                    candidates.append((ppm, nid, data))
                candidates.sort(key=lambda x: x[0])
                self.log("     → Nœuds GraphML les plus proches :")
                for ppm_e, nid, d in candidates[:3]:
                    self.log(f"       • ID={nid}  m/z={d.get('_mz',0):.4f}"
                             f"  RT={d.get('_rt',0):.2f}  Δppm={ppm_e:.1f}")
                self.log("     → Conseil : vérifiez que le GraphML vient du même job MZmine")
            elif self.net_edges:
                sample = list(self.net_edges.keys())[:5]
                self.log(f"     → Edges chargés mais pas de GraphML. "
                         f"Exemples d'IDs : {sample}")
                self.log("     → Chargez aussi le .graphml pour le matching m/z+RT")
            return []

        strat_labels = {1:"Feature ID",2:"m/z+RT strict",3:"m/z+RT relâché",
                        4:"m/z seul",5:"edges CSV",99:"—"}
        nb_count = len(self.net_edges.get(best_nid, set()))
        self.log(f"  📡 Nœud trouvé : ID={best_nid} "
                 f"[stratégie : {strat_labels[best_strat]}] → "
                 f"{nb_count} voisins")

        # ── Construire la liste des voisins ───────────────────────────
        neighbors = []
        for nb_id in self.net_edges.get(best_nid, set()):
            nb_data = self.net_nodes.get(nb_id, {})
            mz_nb   = nb_data.get("_mz", 0)
            rt_nb   = nb_data.get("_rt", 0)

            # Annotation : parcourir tous les attributs du nœud voisin
            ann = "—"; cls = "—"; formula = "—"
            for k, v in nb_data.items():
                if not v or str(v).strip() in ("", "null", "nan", "None"):
                    continue
                kl = k.lower()
                if any(x in kl for x in ("name","compound","annotation",
                                          "library","gnps","match")):
                    if ann == "—" or len(str(v)) > len(ann):
                        ann = str(v)[:70]
                if any(x in kl for x in ("class","pathway","npc","superclass")):
                    if cls == "—":
                        cls = str(v)[:50]
                if any(x in kl for x in ("formula","molecular_formula","sirius")):
                    if formula == "—":
                        formula = str(v)[:30]

            # Si m/z du voisin absent du GraphML → essayer de le retrouver
            # dans la feature table par node_id = feature_id
            int_cx = 0
            feat_annotation = "—"
            if self.df is not None:
                df_src = self.df.copy()
                # D'abord par Feature ID = nb_id
                found_row = None
                for id_col in ("row ID","id","ID","feature_id","feature ID"):
                    if id_col in df_src.columns:
                        mask_id = df_src[id_col].astype(str).str.strip() == str(nb_id).strip()
                        if mask_id.any():
                            found_row = df_src[mask_id].iloc[0]
                            break
                # Sinon par m/z
                if found_row is None and mz_nb > 0:
                    df_src["mz_num"] = pd.to_numeric(
                        df_src.get("mz", pd.Series(dtype=float)), errors="coerce")
                    mask_mz = (df_src["mz_num"] - mz_nb).abs() < (mz_nb * 20 / 1e6)
                    if mask_mz.any():
                        found_row = df_src[mask_mz].iloc[0]
                        if mz_nb == 0:
                            mz_nb = float(found_row.get("mz_num", 0))

                if found_row is not None:
                    cols = self.get_cols()
                    for c in cols:
                        found_row[c] = pd.to_numeric(
                            found_row.get(c, 0), errors="coerce") or 0
                    int_cx = float(max(found_row[c] for c in cols)) if cols else 0
                    # Enrichir l'annotation avec les données CX
                    cx_ann = self.molecule_name(found_row)
                    if cx_ann and cx_ann not in ("Unknown","—",""):
                        feat_annotation = cx_ann[:70]
                        if ann == "—":
                            ann = feat_annotation

            neighbors.append({
                "node_id":        nb_id,
                "mz":             mz_nb,
                "rt":             rt_nb,
                "delta_mz":       mz_nb - mz_target if mz_nb > 0 else 0,
                "annotation":     ann,
                "feat_annotation":feat_annotation,
                "class":          cls,
                "formula":        formula,
                "int_cx":         int_cx,
            })

        # Trier : voisins annotés en premier, puis par |Δmz|
        neighbors.sort(key=lambda x: (
            0 if x["annotation"] not in ("—","") else 1,
            abs(x["delta_mz"])
        ))
        return neighbors

    # ─────────────────────────────────────────────────────────────────
    # ✅ TABLE DE Δmz INTERPRÉTÉS — FAMILLES STRUCTURALES
    # ─────────────────────────────────────────────────────────────────

    # Différences de masse entre membres d'une même famille.
    # Format : (Δmz_min, Δmz_max, interprétation, famille)
    DELTA_MZ_TABLE = [
        # ── Modifications communes ─────────────────────────────────
        ( 13.98,  14.02, "+CH₂ (homologue)",                     "Général"),
        ( 27.98,  28.02, "+CO ou +C₂H₄",                        "Général"),
        ( 15.98,  16.02, "+O (hydroxylation)",                   "Général"),
        ( 31.96,  32.04, "+2O (dihydroxylation)",                "Général"),
        ( 17.00,  17.04, "+OH (hydroxylation)",                  "Général"),
        ( 1.978,  1.982, "+2H (réduction double liaison)",       "Général"),
        ( 42.00,  42.06, "+Acétyl (CH₂CO)",                     "Général"),
        ( 56.02,  56.08, "+Isoprène (C₄H₈)",                    "Terpènes"),
        (162.05, 162.07, "+Hexose (glucose, galactose)",         "Glycosides"),
        (146.06, 146.07, "+Desoxyhexose (rhamnose, fucose)",     "Glycosides"),
        (204.07, 204.09, "+HexNAc (N-acétylhexosamine)",        "Glycosides"),

        # ── Sidérophores (famille Desferrioxamine) ────────────────
        ( 39.99,  40.05, "Desferrioxamine B→E : +succinyle cyclique (−H₂O)", "Siderophore"),
        ( 26.01,  26.05, "Desferrioxamine série : Δ C₂H₂",      "Siderophore"),
        ( 40.03,  40.05, "DFO linéaire → cyclique (+C₂H₄O−H₂O)","Siderophore"),
        ( 68.02,  68.06, "Siderophore : +hydroxybutyryle",       "Siderophore"),
        ( 86.07,  86.09, "Siderophore : +methyl-succinyle",      "Siderophore"),

        # ── PKS / Macrolides ──────────────────────────────────────
        ( 16.03,  16.05, "Érythromycine A→B : −OH",             "PKS Macrolide"),
        ( 14.01,  14.03, "Série homologue PKS : +CH₂",          "PKS"),
        ( 28.03,  28.05, "PKS : +2×CH₂ ou +CO",                "PKS"),
        ( 44.02,  44.04, "PKS : +CO₂ ou +acétyle",              "PKS"),
        (  2.01,   2.03, "PKS : déhydratation (+H₂)",           "PKS"),

        # ── NRPS / Lipopeptides ───────────────────────────────────
        ( 99.06,  99.08, "+Valine (NRPS)",                      "NRPS"),
        (113.08, 113.10, "+Leucine/Isoleucine (NRPS)",          "NRPS"),
        (131.07, 131.09, "+Méthionine (NRPS)",                  "NRPS"),
        (163.06, 163.08, "+Phénylalanine (NRPS)",               "NRPS"),
        ( 87.03,  87.05, "+Sérine (NRPS)",                      "NRPS"),
        ( 57.02,  57.04, "+Glycine (NRPS)",                     "NRPS"),
        ( 71.04,  71.06, "+Alanine (NRPS)",                     "NRPS"),
        (128.09, 128.11, "+Lysine (NRPS)",                      "NRPS"),
        (156.10, 156.12, "+Arginine (NRPS)",                    "NRPS"),

        # ── Prodiginines ──────────────────────────────────────────
        ( 14.01,  14.03, "Prodiginine : +CH₂ (homologue alkyle)","Prodiginine"),
        ( 28.03,  28.05, "Prodiginine : +C₂H₄",                "Prodiginine"),

        # ── Adducts / Artefacts ───────────────────────────────────
        ( 21.98,  22.02, "Adduct Na−H (+21.98)",                "Adduct"),
        ( 37.95,  37.97, "Adduct K−H (+37.95)",                 "Adduct"),
        ( 17.99,  18.01, "+H₂O (réhydratation)",                "Adduct/Artefact"),
        ( 17.99,  18.01, "−H₂O (déshydratation)",               "Adduct/Artefact"),
        ( 43.96,  44.02, "+CO₂ (décarboxylation)",              "Artefact"),
    ]

    def interpret_delta_mz(self, delta_mz: float) -> list:
        """
        Interprète un Δmz en cherchant dans DELTA_MZ_TABLE.
        Retourne une liste de (interprétation, famille) triée par pertinence.
        Teste aussi le Δmz négatif (perte).
        """
        results = []
        absdmz  = abs(delta_mz)
        sign    = "+" if delta_mz >= 0 else "−"

        for (dmin, dmax, interp, famille) in self.DELTA_MZ_TABLE:
            if dmin <= absdmz <= dmax:
                label = interp.replace("+", sign) if delta_mz < 0 else interp
                results.append((label, famille))

        # Comparaison avec les masses connues (autres membres de KNOWN_MOLECULES)
        for (mol_name, neutral_mass, mol_class, *_) in self.KNOWN_MOLECULES:
            for adduct, delta_ad in self.ADDUCT_DELTAS.items():
                mz_known = neutral_mass + delta_ad
                diff = abs(absdmz - abs(mz_known - 0))
                if diff < 0.02 and mol_class:
                    pass  # trop complexe sans contexte

        return results

    def analyze_neighbors_by_family(self, mol_name: str, mz_target: float,
                                    neighbors: list) -> str:
        """
        Pour une molécule cible et ses voisins réseau, interprète
        chaque Δmz et propose une identification probable.
        Retourne un texte formaté pour le panneau d'information.
        """
        if not neighbors:
            return ""

        # Trouver la famille de la molécule cible dans KNOWN_MOLECULES
        target_family = "—"
        target_neutral = 0.0
        for (nm, mass, cls, *_) in self.KNOWN_MOLECULES:
            if nm.lower() in mol_name.lower() or mol_name.lower() in nm.lower():
                target_family  = cls
                target_neutral = mass
                break

        lines = [
            f"\n{'─'*55}",
            f"🧬 ANALYSE STRUCTURALE DES VOISINS",
            f"   Molécule cible   : {mol_name}",
            f"   Famille          : {target_family}",
            f"   Masse neutre th. : {target_neutral:.4f} Da  (si connue)",
            f"{'─'*55}",
        ]

        # Chercher d'autres membres connus de la même famille
        known_family_members = [
            (nm, mass, cls)
            for (nm, mass, cls, *_) in self.KNOWN_MOLECULES
            if cls == target_family and nm != mol_name
        ]
        if known_family_members:
            lines.append(f"\n   Membres connus de la famille '{target_family}' :")
            for nm, mass, _ in known_family_members:
                for adduct, delta_ad in self.ADDUCT_DELTAS.items():
                    mz_th = mass + delta_ad
                    # Chercher si ce membre est dans les voisins
                    for nb in neighbors:
                        nb_mz = nb.get("mz", 0)
                        if nb_mz > 0 and abs(nb_mz - mz_th) < mz_th * 15 / 1e6:
                            lines.append(
                                f"   ✅ {nm} ({adduct}) → "
                                f"m/z={nb_mz:.4f}  ID={nb['node_id']}"
                            )

        lines.append(f"\n   Interprétation des Δmz ({len(neighbors)} voisins) :")
        lines.append(f"   {'─'*50}")

        n_identified = 0
        for nb in neighbors[:20]:
            dmz    = nb.get("delta_mz", 0)
            nb_mz  = nb.get("mz", 0)
            nb_ann = nb.get("annotation", "—")
            nb_id  = nb.get("node_id", "?")

            if nb_mz <= 0:
                continue

            # Interpréter le Δmz
            interpretations = self.interpret_delta_mz(dmz)

            # Chercher si ce voisin correspond à un membre connu
            known_match = None
            for (nm, mass, cls, *_) in self.KNOWN_MOLECULES:
                for adduct, delta_ad in self.ADDUCT_DELTAS.items():
                    mz_th = mass + delta_ad
                    if abs(nb_mz - mz_th) < mz_th * 15 / 1e6:
                        known_match = f"{nm} [{adduct}]"
                        break
                if known_match:
                    break

            # Construire la ligne
            if known_match:
                icon = "🎯"
                n_identified += 1
            elif interpretations:
                icon = "🔬"
            elif nb_ann != "—":
                icon = "🟢"
            else:
                icon = "❓"

            dmz_str = f"{dmz:+.4f}"
            lines.append(
                f"\n   {icon} Voisin ID={nb_id}  m/z={nb_mz:.4f}  Δmz={dmz_str}"
            )
            if known_match:
                lines.append(f"      → CORRESPOND À : {known_match}")
                n_identified += 1
            if nb_ann != "—":
                lines.append(f"      Annot bibliothèque : {nb_ann[:60]}")
            if interpretations:
                for interp, famille in interpretations[:2]:
                    lines.append(f"      Δmz interprété : {interp}  [{famille}]")
            if not known_match and not interpretations and nb_ann == "—":
                lines.append(f"      → Structure inconnue — candidat nouveau composé")
            lines.append(f"      Int. dataset : {nb.get('int_cx',0):.0f}")

        # Résumé
        n_unkn = sum(
            1 for nb in neighbors
            if nb.get("annotation","—") == "—"
            and not self.interpret_delta_mz(nb.get("delta_mz",0))
        )
        lines.append(f"\n{'─'*55}")
        lines.append(f"📊 BILAN VOISINAGE :")
        lines.append(f"   🎯 Membres connus identifiés : {n_identified}")
        lines.append(
            f"   ❓ Structures inconnues      : {n_unkn}  ← nouvelles molécules candidates")
        lines.append(
            f"   → Priorité article : voisins 🎯 (confirment la famille)"
            f" + ❓ (nouveautés)")

        return "\n".join(lines)


    # ============================================================
    # EXPORT 35 CANDIDATS + VOISINS DU RÉSEAU
    # ============================================================

    def export_35_candidates_network_excel(self):
        """
        Exporte les candidats trouvés par la recherche BATCH
        avec leurs voisins du réseau moléculaire.

        Feuilles Excel :
        1. 35_candidates
        2. network_summary
        3. network_neighbors
        """

        if not hasattr(self, "_batch_found") or not self._batch_found:
            self.log(
                "⚠️ Lancez d'abord '🧪 Recherche BATCH — toutes molécules connues'"
            )
            return

        if not hasattr(self, "net_edges") or not self.net_edges:
            self.log(
                "⚠️ Le réseau moléculaire n'est pas chargé. "
                "Chargez d'abord le GraphML/edges."
            )
            return

        path = filedialog.asksaveasfilename(
            defaultextension=".xlsx",
            filetypes=[
                ("Excel", "*.xlsx"),
                ("Tous les fichiers", "*.*")
            ],
            title="Exporter candidats + voisins réseau",
            initialfile="A34_35_candidates_network.xlsx"
        )

        if not path:
            return

        candidates_rows = []
        summary_rows = []
        neighbor_rows = []

        for i, candidate in enumerate(self._batch_found, start=1):

            molecule = candidate.get("Molecule", "Unknown")

            try:
                mz = float(candidate.get("mz_obs", 0))
            except Exception:
                mz = 0.0

            try:
                rt = float(candidate.get("RT_obs", 0))
            except Exception:
                rt = 0.0

            feature_id = candidate.get("feature_id", "—")

            candidates_rows.append({
                "Candidate_No": i,
                "Molecule": molecule,
                "Class": candidate.get("Classe", "—"),
                "Activity": candidate.get("Activite", "—"),
                "Neutral_mass_Da": candidate.get("Masse_neutre", "—"),
                "Adduct": candidate.get("Meilleur_adduct", "—"),
                "Observed_mz": mz,
                "RT_min": rt,
                "Error_ppm": candidate.get("Erreur_ppm", "—"),
                "Best_medium": candidate.get("Milieu_max", "—"),
                "Max_intensity": candidate.get("Intensite_max", 0),
                "Nb_media": candidate.get("Nb_milieux", "—"),
                "Specificity": candidate.get("Specificite", "—"),
                "Annotation_CX": candidate.get("Annotation_CX", "—"),
                "Source_CX": candidate.get("Source_CX", "—"),
                "MSI_level": candidate.get("MSI_level", "—"),
                "MSI_label": candidate.get("MSI_label", "—"),
                "Feature_ID": feature_id,
            })

            neighbors = self._get_neighbors(
                mz_target=mz,
                rt_target=rt,
                feature_id=feature_id
            )

            n_total = len(neighbors)

            n_annotated = sum(
                1 for nb in neighbors
                if nb.get("annotation", "—") not in ("—", "", "Unknown")
            )

            n_unknown = n_total - n_annotated

            summary_rows.append({
                "Candidate_No": i,
                "Molecule": molecule,
                "Feature_ID": feature_id,
                "Observed_mz": mz,
                "RT_min": rt,
                "Total_network_neighbors": n_total,
                "Annotated_neighbors": n_annotated,
                "Unannotated_neighbors": n_unknown,
            })

            for rank, nb in enumerate(neighbors, start=1):

                annotation = nb.get("annotation", "—")

                neighbor_rows.append({
                    "Candidate_No": i,
                    "Target_molecule": molecule,
                    "Target_feature_ID": feature_id,
                    "Target_mz": mz,
                    "Target_RT": rt,
                    "Neighbor_rank": rank,
                    "Neighbor_node_ID": nb.get("node_id", "—"),
                    "Neighbor_mz": nb.get("mz", 0),
                    "Neighbor_RT": nb.get("rt", 0),
                    "Delta_mz_Da": nb.get("delta_mz", 0),
                    "Annotation": annotation,
                    "Feature_annotation": nb.get("feat_annotation", "—"),
                    "Formula": nb.get("formula", "—"),
                    "Class": nb.get("class", "—"),
                    "Intensity_CX": nb.get("int_cx", 0),
                    "Annotation_status": (
                        "Annotated"
                        if annotation not in ("—", "", "Unknown")
                        else "Unannotated"
                    )
                })

        df_candidates = pd.DataFrame(candidates_rows)
        df_summary = pd.DataFrame(summary_rows)
        df_neighbors = pd.DataFrame(neighbor_rows)

        try:

            with pd.ExcelWriter(path, engine="openpyxl") as writer:

                df_candidates.to_excel(
                    writer,
                    sheet_name="35_candidates",
                    index=False
                )

                df_summary.to_excel(
                    writer,
                    sheet_name="network_summary",
                    index=False
                )

                df_neighbors.to_excel(
                    writer,
                    sheet_name="network_neighbors",
                    index=False
                )

            from openpyxl import load_workbook
            from openpyxl.styles import Font, PatternFill, Alignment

            wb = load_workbook(path)

            for ws in wb.worksheets:

                ws.freeze_panes = "A2"
                ws.auto_filter.ref = ws.dimensions

                for cell in ws[1]:
                    cell.font = Font(
                        bold=True,
                        color="FFFFFF"
                    )
                    cell.fill = PatternFill(
                        "solid",
                        fgColor="1a3a6e"
                    )
                    cell.alignment = Alignment(
                        horizontal="center",
                        vertical="center",
                        wrap_text=True
                    )

                for column_cells in ws.columns:

                    max_length = 0

                    for cell in column_cells:
                        try:
                            length = len(str(cell.value))
                            max_length = max(max_length, length)
                        except Exception:
                            pass

                    ws.column_dimensions[
                        column_cells[0].column_letter
                    ].width = min(max_length + 3, 45)

            wb.save(path)

            self.log(
                "\n" +
                "=" * 65 +
                "\n"
                "✅ EXPORT CANDIDATS + RÉSEAU TERMINÉ\n"
                + "=" * 65
            )

            self.log(
                f"   Candidats exportés : {len(df_candidates)}"
            )

            self.log(
                f"   Voisins réseau     : {len(df_neighbors)}"
            )

            self.log(
                f"   Fichier             : {path}"
            )

            self.log("\n   Feuilles créées :")
            self.log("   • 35_candidates")
            self.log("   • network_summary")
            self.log("   • network_neighbors")

        except Exception as e:

            self.log(
                f"❌ Erreur lors de l'export Excel : {e}"
            )

    def export_msi_table(self):
        """
        Export tableau MSI (Metabolomics Standards Initiative) pour article.
        Niveaux : 1=standard pur+MS2 · 2=bibliothèque spectrale · 3=masse+RT · 4=classe seule
        """
        if self.known_df is None or not hasattr(self, '_batch_rows_export'):
            self.log("⚠️ Lancez d'abord 🧪 Recherche BATCH pour générer les données")
            return

        rows_export = self._batch_rows_export
        strain      = self.selected_strain.get()

        def msi_level(feat):
            ann   = feat.get("Annotation_CX", "").strip().lower()
            src   = feat.get("Source_CX", "").strip()
            err   = feat.get("Erreur_ppm", 99) or 99
            intens= feat.get("Intensite_max", 0)
            mol   = feat.get("Molecule_cible", "").lower()
            noms_directs = ["deferrioxamine e","ectoine","leupeptin","hqno",
                            "diprotin a","myriocin","actinorhodine","cycloheximide",
                            "rimocidin","staurosporine","germicidin","coelimycin"]
            if any(n in ann for n in noms_directs):
                return 2, "Bibliothèque spectrale — nom direct dans CX"
            if src in ("BL","GNPS") and not ann.startswith("mz"):
                return 2, "Bibliothèque spectrale (BL/GNPS)"
            series = ["germicidin","alkylresorcinol","cyclo(","desferrioxamine",
                      "scb","coelimycin","streptophenazine","diketopiperazine"]
            for s in series:
                if s in mol:
                    if err < 5.0 and intens > 1000:
                        return 2, "Série homologue cohérente (masse+RT+famille)"
                    return 3, "Série homologue (masse+RT)"
            if err < 3.0 and intens > 500:
                return 3, "Masse exacte <3 ppm + RT cohérent"
            if err < 10.0:
                return 3, "Masse exacte <10 ppm + RT cohérent"
            return 4, "Masse seule"

        best = {}
        for feat in rows_export:
            mol   = feat["Molecule_cible"]
            intens= feat["Intensite_max"]
            if mol not in best or intens > best[mol]["Intensite_max"]:
                best[mol] = feat

        msi_rows = []
        for mol, feat in sorted(best.items(), key=lambda x: -x[1]["Intensite_max"]):
            niveau, justif = feat.get("MSI_level", 0), feat.get("MSI_label", "—")
            row = {
                "No":                   len(msi_rows)+1,
                "Molecule":             mol,
                "Class":                feat["Classe"],
                "Activity":             feat["Activite"],
                "Molecular_formula":    feat.get("Formule","—"),
                "Exact_mass_Da":        feat["Masse_neutre_th"],
                "mz_observed":          feat["mz_obs"],
                "Adduct":               feat["Adduct"],
                "Error_ppm":            feat["Erreur_ppm"],
                "RT_obs_min":           feat["RT_obs"],
                "RT_expected_min":      feat["RT_attendu"],
                "Peak_area_max":        feat["Intensite_max"],
                "Best_medium":          feat["Milieu_max"],
                "Specificity":          feat["Specificite"],
                "Nb_media":             feat["Nb_milieux"],
                "CX_annotation":        feat["Annotation_CX"],
                "CX_source":            feat["Source_CX"],
                "MSI_level":            niveau,
                "MSI_justification":    justif,
                "Strain":               strain,
                "Note_article":         ("Standard required (MSI-1)" if niveau>=3
                                         else "Confirm by MS2 for MSI-1"),
            }
            msi_rows.append(row)

        df_msi = pd.DataFrame(msi_rows)

        self.text.delete("1.0","end")
        self.text.insert("end",
            "📋 TABLEAU MSI — NIVEAUX DE CONFIANCE\n"
            + "="*60 + "\n"
            + f"  Souche  : {strain}\n"
            + f"  Total   : {len(df_msi)} molécules\n\n"
        )
        labels = {0:"Candidats masse/RT (non annotés)", 1:"MSI-1 ★★★★ Confirmé (standard+MS2)",
                  2:"MSI-2 ★★★  Probable (bibliothèque)",
                  3:"MSI-3 ★★   Putative (masse+RT)",
                  4:"MSI-4 ★    Classe seule"}
        for niv in [1,2,3,4,0]:
            sub = df_msi[df_msi["MSI_level"]==niv]
            if len(sub)==0: continue
            self.text.insert("end", f"\n{labels[niv]} — {len(sub)} molécule(s)\n" + "─"*55+"\n")
            for _,r in sub.iterrows():
                self.text.insert("end",
                    f"  • {r['Molecule']:<38s} "
                    f"mz={r['mz_observed']:.4f} | RT={r['RT_obs_min']:.2f} | "
                    f"err={r['Error_ppm']:.1f} ppm | Intens={r['Peak_area_max']:.0f}\n"
                    f"    → {r['MSI_justification']}\n"
                )
        n2 = len(df_msi[df_msi["MSI_level"]==2])
        n3 = len(df_msi[df_msi["MSI_level"]==3])
        self.text.insert("end",
            "\n"+"="*60+"\n"
            f"  MSI-2 publiables directement : {n2}\n"
            f"  MSI-3 publiables avec remarque: {n3}\n"
            f"  Total publiables             : {n2+n3}\n"
        )
        self.log(f"✅ Tableau MSI : {len(df_msi)} molécules ({n2} MSI-2, {n3} MSI-3)")

        path = filedialog.asksaveasfilename(
            defaultextension=".xlsx",
            filetypes=[("Excel","*.xlsx"),("CSV","*.csv")],
            title="Export tableau MSI pour article",
            initialfile=f"tableau_MSI_{strain}.xlsx",
        )
        if not path: return

        if path.endswith(".xlsx"):
            with pd.ExcelWriter(path, engine="openpyxl") as writer:
                df_msi.to_excel(writer, sheet_name="MSI_complet", index=False)
                df_msi[df_msi["MSI_level"]==2].to_excel(writer, sheet_name="MSI-2_Probables", index=False)
                df_msi[df_msi["MSI_level"]==3].to_excel(writer, sheet_name="MSI-3_Putatives", index=False)
                # Format journal (anglais)
                cols_j = ["No","Molecule","Class","Activity","Molecular_formula",
                          "Exact_mass_Da","mz_observed","Adduct","Error_ppm",
                          "RT_obs_min","Peak_area_max","Best_medium","Specificity",
                          "MSI_level","CX_source"]
                dj = df_msi[cols_j].copy()
                dj.columns = ["No.","Compound","Class","Biological activity",
                              "Molecular formula","Exact mass (Da)","Observed m/z",
                              "Adduct","Error (ppm)","RT (min)","Peak area",
                              "Best medium","Specificity","MSI level","Source"]
                dj.to_excel(writer, sheet_name="Journal_format_EN", index=False)
            try:
                from openpyxl import load_workbook
                from openpyxl.styles import Font, PatternFill, Alignment
                wb = load_workbook(path)
                msi_colors = {"1":"C6EFCE","2":"DDEBF7","3":"FFF2CC","4":"FCE4D6"}
                for ws in wb.worksheets:
                    for col in ws.columns:
                        mx = max((len(str(c.value)) if c.value else 0) for c in col)
                        ws.column_dimensions[col[0].column_letter].width = min(mx+3,42)
                    for cell in ws[1]:
                        cell.font      = Font(bold=True, color="FFFFFF")
                        cell.fill      = PatternFill("solid", fgColor="1a3a6e")
                        cell.alignment = Alignment(horizontal="center",wrap_text=True)
                    msi_col = next((i for i,c in enumerate(ws[1],1)
                                    if c.value and "MSI" in str(c.value) and "level" in str(c.value).lower()), None)
                    if msi_col:
                        for row in ws.iter_rows(min_row=2, max_row=ws.max_row):
                            val = str(row[msi_col-1].value)
                            if val in msi_colors:
                                for cell in row:
                                    cell.fill = PatternFill("solid", fgColor=msi_colors[val])
                wb.save(path)
            except Exception as e:
                self.log(f"⚠️ Mise en forme partielle : {e}")
            self.log(f"✅ Export MSI Excel : {path}")
        elif path.endswith(".csv"):
            df_msi.to_csv(path, index=False, sep=";", encoding="utf-8-sig")
            self.log(f"✅ Export MSI CSV : {path}")

            df_msi.to_csv(path, index=False, sep=";", encoding="utf-8-sig")
            self.log(f"✅ Export MSI CSV : {path}")

    # ─────────────────────────────────────────────────────────────────
    # ✅ LISTE UNIFIÉE — BATCH + ANNOTATIONS CX (GNPS/SIRIUS/BL)
    # ─────────────────────────────────────────────────────────────────

    def extract_annotated_from_cx(self) -> pd.DataFrame:
        """Extrait toutes les molécules annotées dans le CX (GNPS/SIRIUS/BL)."""
        if self.df is None:
            return pd.DataFrame()
        df, cols = self.filtered_df()
        if len(df) == 0:
            return pd.DataFrame()
        df = df.copy()
        for c in cols:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
        df["max_signal"] = df[cols].max(axis=1)
        rows = []
        for _, row in df.iterrows():
            mol_name = self.molecule_name(row)
            if not mol_name or str(mol_name).startswith("mz") or mol_name == "Unknown":
                continue
            src = "BL"
            for ann_col in ("library_compound_name","Sirius_name","compound_name","Name"):
                if ann_col in row.index:
                    v = str(row.get(ann_col,""))
                    if v and v not in ("","nan","None","null"):
                        src = ("GNPS" if "library" in ann_col.lower() else
                               "SIRIUS" if "sirius" in ann_col.lower() else "BL")
                        break
            try:    mz = float(row.get("mz",0))
            except: mz = 0
            try:    rt = float(row.get("rt",0))
            except: rt = 0
            npc_class = str(row.get("NPC#class",""))
            npc_path  = str(row.get("NPC#pathway",""))
            formula   = str(row.get("Sirius_molecularFormula",
                              row.get("molecular_formula","")))
            r = {
                "mol":        mol_name,
                "source":     src,
                "mz":         mz,
                "rt":         rt,
                "npc_class":  npc_class if npc_class not in ("","nan","None") else "—",
                "npc_path":   npc_path  if npc_path  not in ("","nan","None") else "—",
                "formula":    formula   if formula    not in ("","nan","None") else "—",
                "max_signal": float(row["max_signal"]),
                "feature_id": self._get_feature_id(row),
                "MSI_level":  0,
                "MSI_label":  "Annotation CX seule (non vérifiée)",
                "in_batch":   False,
                "specificite":"—",
            }
            for c in cols:
                r[c] = float(row.get(c,0))
            rows.append(r)
        return pd.DataFrame(rows) if rows else pd.DataFrame()

    def build_unified_molecule_list(self):
        """
        Fusion BATCH + Annotations CX → self.unified_df.
        Upgrade MSI, identifie nouvelles molécules, exporte Excel 4 feuilles.
        """
        if self.df is None:
            self.log("⚠️ Chargez d'abord un fichier CX/CSV"); return
        _, cols = self.filtered_df()
        if not cols:
            self.log("⚠️ Aucune colonne d'intensité trouvée"); return

        self.log("\n" + "="*55)
        self.log("  🔗 CONSTRUCTION LISTE UNIFIÉE")
        self.log("="*55)

        # ── BATCH ──
        batch_rows = []
        if hasattr(self, "_batch_rows_export") and self._batch_rows_export:
            best = {}
            for feat in self._batch_rows_export:
                mol = feat["Molecule_cible"]
                if mol not in best or feat["Intensite_max"] > best[mol]["Intensite_max"]:
                    best[mol] = feat
            for mol, feat in best.items():
                r = {
                    "mol":        mol,
                    "source":     feat.get("Source_CX","BATCH"),
                    "mz":         feat.get("mz_obs",0),
                    "rt":         feat.get("RT_obs",0),
                    "npc_class":  feat.get("Classe","—"),
                    "npc_path":   "—",
                    "formula":    feat.get("Formule","—"),
                    "max_signal": feat.get("Intensite_max",0),
                    "feature_id": feat.get("feature_id","—"),
                    "MSI_level":  feat.get("MSI_level",4),
                    "MSI_label":  feat.get("MSI_label","MSI-4"),
                    "in_batch":   True,
                    "specificite":feat.get("Specificite","—"),
                }
                for c in cols:
                    key = f"Int_{c}" if not c.startswith("Int_") else c
                    r[c] = float(feat.get(key, feat.get(c,0)))
                batch_rows.append(r)
            self.log(f"  BATCH          : {len(batch_rows)} molécules")
        else:
            self.log("  ⚠️ BATCH non lancé — lancez 🧪 Recherche BATCH d'abord")

        # ── Annotations CX ──
        cx_df = self.extract_annotated_from_cx()
        self.log(f"  Annotations CX : {len(cx_df)} molécules (GNPS/SIRIUS/BL)")

        # ── Fusion ──
        def norm(n):
            return (str(n).lower()
                    .replace("[gnps] ","").replace("[sirius] ","")
                    .replace("[bl] ","").replace("[class] ","").strip())

        unified = list(batch_rows)
        batch_names = {norm(r["mol"]): i for i,r in enumerate(batch_rows)}
        new_from_cx = 0; confirmed = 0

        for _, cx_row in cx_df.iterrows():
            cx_n = norm(cx_row["mol"])
            matched = next((k for k in batch_names
                            if cx_n in k or k in cx_n), None)
            if matched:
                idx = batch_names[matched]
                if False:  # désactivé : une annotation CX seule ne donne pas le niveau 2
                    unified[idx]["MSI_level"] = 2
                    unified[idx]["MSI_label"] = "MSI-2 ✅ BATCH + Annotation CX"
                    unified[idx]["source"]    = unified[idx]["source"] + "+CX"
                    confirmed += 1
            else:
                r = cx_row.to_dict()
                r["in_batch"] = False
                unified.append(r)
                new_from_cx += 1

        self.log(f"  ✅ Upgrades → MSI-2 : {confirmed}")
        self.log(f"  🆕 Nouvelles CX     : {new_from_cx}")
        self.log(f"  📊 TOTAL            : {len(unified)} molécules")

        msi_cnt = {}
        for r in unified:
            l = r.get("MSI_level",4)
            msi_cnt[l] = msi_cnt.get(l,0) + 1
        self.log(f"  🟢 MSI-2 : {msi_cnt.get(2,0)}  🟡 MSI-3 : {msi_cnt.get(3,0)}"
                 f"  ⚪ MSI-4 : {msi_cnt.get(4,0)}")

        # ── Stocker ──
        unified_df = pd.DataFrame(unified)
        int_cols   = [c for c in cols if c in unified_df.columns]
        for c in int_cols:
            unified_df[c] = pd.to_numeric(unified_df[c], errors="coerce").fillna(0)
        unified_df["max_signal"] = unified_df[int_cols].max(axis=1)
        unified_df = unified_df.sort_values("max_signal",ascending=False).reset_index(drop=True)
        self.unified_df   = unified_df
        self.unified_cols = int_cols

        # Top 15
        self.log(f"\n  Top 15 par intensité :")
        for i, row in unified_df.head(15).iterrows():
            msi  = int(row.get("MSI_level",4))
            icon = "🟢" if msi==2 else "🟡" if msi==3 else "⚪"
            self.log(f"  {i+1:<3} {icon} MSI-{msi}  "
                     f"{str(row['mol'])[:40]:<42}"
                     f"{row['max_signal']:>10.0f}  {row.get('source','?')}")

        # Nouvelles hors BATCH
        new_mols = unified_df[~unified_df["in_batch"]]
        if len(new_mols) > 0:
            self.log(f"\n  🆕 Nouvelles molécules annotées (hors BATCH) :")
            for _, r in new_mols.head(20).iterrows():
                self.log(f"     • {str(r['mol'])[:50]}  "
                         f"src={r.get('source','?')}  "
                         f"Int={r['max_signal']:.0f}  "
                         f"classe={str(r.get('npc_class','—'))[:25]}")

        self.log(f"\n✅ Prêt → 🌡️ Heatmap Unifiée  |  📊 ACP Unifiée")

        # ── Export Excel ──
        path = filedialog.asksaveasfilename(
            defaultextension=".xlsx",
            filetypes=[("Excel","*.xlsx")],
            title="Exporter liste unifiée"
        )
        if not path: return
        exp_cols = ["mol","MSI_level","MSI_label","source","in_batch",
                    "mz","rt","formula","npc_class","npc_path",
                    "max_signal","specificite"] + int_cols
        exp_df = unified_df[[c for c in exp_cols if c in unified_df.columns]]
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            exp_df.to_excel(writer, sheet_name="Liste_unifiée",        index=False)
            exp_df[exp_df["MSI_level"]==2].to_excel(
                writer, sheet_name="MSI-2_Article",                    index=False)
            exp_df[~exp_df["in_batch"]].to_excel(
                writer, sheet_name="Nouvelles_CX",                     index=False)
            exp_df[exp_df["MSI_level"]>=3].to_excel(
                writer, sheet_name="MSI-3-4_Supplémentaire",           index=False)
        self.log(f"✅ Export : {path}")

    def heatmap_unified(self):
        """Heatmap sur la liste unifiée BATCH + CX. Labels ● MSI-2 ○ MSI-3 · MSI-4."""
        if not hasattr(self,"unified_df") or self.unified_df is None:
            self.log("⚠️ Lancez d'abord '🔗 Liste unifiée BATCH + CX'"); return
        df   = self.unified_df.copy()
        cols = self.unified_cols
        if not cols:
            self.log("⚠️ Aucune colonne d'intensité"); return

        short_cols = [c.replace("Int_","") for c in cols]
        mat = np.log10(df[cols].astype(float) + 1)

        def make_label(row):
            msi  = row.get("MSI_level",4)
            icon = "●" if msi==2 else "○" if msi==3 else "·"
            name = (str(row["mol"])
                    .replace("[GNPS] ","").replace("[SIRIUS] ","")
                    .replace("[BL] ","").replace("[CLASS] ",""))
            return f"{icon} {name[:38]}"

        mat.index   = df.apply(make_label, axis=1)
        mat.columns = short_cols
        mat = mat.loc[mat.max(axis=1).sort_values(ascending=False).index]
        if len(mat) > 60:
            mat = mat.head(60)
            self.log("ℹ️ Heatmap limitée à 60 molécules")

        n_mol = len(mat); n_col = len(short_cols)
        fig, ax = plt.subplots(figsize=(max(12,n_col*1.2), max(10,n_mol*0.42)))
        sns.heatmap(mat, cmap="RdYlGn", linewidths=0.3, linecolor="white",
                    ax=ax, annot=(n_mol<=35), fmt=".1f",
                    annot_kws={"size":6},
                    cbar_kws={"label":"log₁₀(Intensité + 1)"}, vmin=0)

        strain = self.selected_strain.get()
        ax.set_title(
            f"Heatmap — Liste unifiée BATCH + Annotations CX · Souche {strain}\n"
            f"● MSI-2 confirmée  ○ MSI-3 putative  · MSI-4 masse seule  "
            f"({n_mol} mol × {n_col} milieux)",
            fontsize=11, fontweight="bold", pad=12)
        ax.set_xlabel("Milieux de culture", fontsize=11)
        ax.set_ylabel("Molécule", fontsize=10)
        ax.set_yticklabels(ax.get_yticklabels(), fontsize=7, rotation=0)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45,
                           ha="right", fontsize=9, fontweight="bold")
        for i, col in enumerate(short_cols):
            m = re.match(r'([A-Za-z0-9]+)\(', col)
            if m and i > 0:
                pm = re.match(r'([A-Za-z0-9]+)\(', short_cols[i-1])
                if pm and pm.group(1) != m.group(1):
                    ax.axvline(x=i, color="white", linewidth=3, zorder=5)
        plt.tight_layout()
        plt.show()
        self.log(f"✅ Heatmap unifiée — {n_mol} mol × {n_col} milieux")

    def pca_unified(self):
        """ACP sur la liste unifiée. Flèches colorées par niveau MSI."""
        if not hasattr(self,"unified_df") or self.unified_df is None:
            self.log("⚠️ Lancez d'abord '🔗 Liste unifiée BATCH + CX'"); return
        from sklearn.preprocessing import StandardScaler
        from sklearn.decomposition import PCA

        df   = self.unified_df.copy()
        cols = self.unified_cols
        if not cols or len(cols) < 3:
            self.log("⚠️ Minimum 3 milieux requis"); return

        short_cols = [c.replace("Int_","") for c in cols]
        X = np.log1p(df[cols].astype(float).values.T)
        X_sc = StandardScaler().fit_transform(X)
        pca  = PCA(n_components=2)
        sc   = pca.fit_transform(X_sc)
        ld   = pca.components_.T
        v1   = pca.explained_variance_ratio_[0]*100
        v2   = pca.explained_variance_ratio_[1]*100

        fig, ax = plt.subplots(figsize=(13,9))
        cmap = plt.cm.tab10(np.linspace(0,1,len(short_cols)))
        for i,(s,lab) in enumerate(zip(sc, short_cols)):
            ax.scatter(s[0],s[1],s=120,color=cmap[i],zorder=5,
                       edgecolors="black",linewidth=0.8)
            ax.annotate(lab,xy=(s[0],s[1]),xytext=(6,4),
                        textcoords="offset points",fontsize=9,
                        fontweight="bold",color=cmap[i])

        scale = 0.85*max(abs(sc).max(), abs(ld).max())
        msi_colors = {2:"#1a6b3c", 3:"#d35400", 4:"#888888"}
        top_idx = np.argsort(np.sqrt(ld[:,0]**2+ld[:,1]**2))[-25:][::-1]

        for idx in top_idx:
            row  = df.iloc[idx]
            msi  = int(row.get("MSI_level",4))
            col  = msi_colors.get(msi,"#888888")
            lx   = ld[idx,0]*scale; ly = ld[idx,1]*scale
            name = (str(row["mol"])
                    .replace("[GNPS] ","").replace("[SIRIUS] ","")
                    .replace("[BL] ","").replace("[CLASS] ",""))[:22]
            ax.annotate("",xy=(lx,ly),xytext=(0,0),
                arrowprops=dict(arrowstyle="->",color=col,
                                lw=1.8 if msi==2 else 1.2))
            ax.text(lx*1.08,ly*1.08,name,fontsize=7,color=col,
                    ha="center",va="center")

        ax.axhline(0,color="gray",lw=0.5,linestyle="--")
        ax.axvline(0,color="gray",lw=0.5,linestyle="--")
        ax.set_xlabel(f"PC1 ({v1:.1f}%)",fontsize=12)
        ax.set_ylabel(f"PC2 ({v2:.1f}%)",fontsize=12)
        strain = self.selected_strain.get()
        ax.set_title(
            f"ACP — Liste unifiée BATCH + Annotations CX  |  Souche {strain}\n"
            f"🟢 MSI-2 confirmées  🟡 MSI-3 putatives  ⚪ MSI-4 masse seule",
            fontsize=11, fontweight="bold")
        from matplotlib.lines import Line2D
        ax.legend(handles=[
            Line2D([0],[0],color="#1a6b3c",lw=2,label="MSI-2 — Confirmée"),
            Line2D([0],[0],color="#d35400",lw=2,label="MSI-3 — Putative"),
            Line2D([0],[0],color="#888888",lw=1.5,label="MSI-4 — Masse seule"),
        ],fontsize=9,loc="lower right")
        plt.tight_layout()
        plt.show()
        self.log(f"✅ ACP unifiée — {len(df)} mol × {len(cols)} milieux | "
                 f"PC1={v1:.1f}% PC2={v2:.1f}%")

    # ✅ Calculateur de masse exacte (formule brute -> masse monoisotopique)
    # Permet de vérifier/corriger une entrée de KNOWN_MOLECULES à partir d'une
    # formule trouvée dans une base fiable (NORINE, MIBiG, PubChem, litterature).
    _ATOMIC_MONO = {
        "C": 12.0000000, "H": 1.00782503207, "N": 14.0030740048, "O": 15.9949146196,
        "S": 31.97207100, "Cl": 34.96885268, "P": 30.97376163, "F": 18.99840322,
        "Br": 78.9183371, "Na": 22.9897692809, "K": 38.9637069, "Fe": 55.9349421,
        "Ca": 39.9625909, "Mg": 23.9850417, "Zn": 63.9291422, "I": 126.904473,
    }

    def calc_exact_mass_from_formula(self):
        """Ouvre une fenetre : saisir une formule brute (ex. C25H48N6O8) ->
        affiche la masse monoisotopique exacte calculee, a comparer/copier
        dans KNOWN_MOLECULES pour corriger une entree."""
        import re as _re
        win = ctk.CTkToplevel(self)
        win.title("Calculateur de masse exacte")
        win.geometry("480x260")

        ctk.CTkLabel(win, text="Formule brute (ex. C25H48N6O8) :",
                     font=("Arial", 13, "bold")).pack(pady=(15, 5))
        entry = ctk.CTkEntry(win, width=300, placeholder_text="C25H48N6O8")
        entry.pack(pady=5)

        result_lbl = ctk.CTkLabel(win, text="", font=("Consolas", 13), justify="left")
        result_lbl.pack(pady=15)

        def compute():
            formula = entry.get().strip()
            if not formula:
                return
            tokens = _re.findall(r'([A-Z][a-z]?)(\d*)', formula)
            total = 0.0
            detail = []
            unknown = []
            for el, cnt in tokens:
                if el == "":
                    continue
                n = int(cnt) if cnt else 1
                if el not in self._ATOMIC_MONO:
                    unknown.append(el)
                    continue
                total += self._ATOMIC_MONO[el] * n
                detail.append(f"{el}{n}")
            if unknown:
                result_lbl.configure(
                    text=f"⚠️ Element(s) non reconnu(s) : {', '.join(unknown)}",
                    text_color="#c0392b")
                return
            result_lbl.configure(
                text=(f"Formule : {' '.join(detail)}\n"
                      f"Masse monoisotopique exacte :\n\n"
                      f"   {total:.4f} Da\n\n"
                      f"→ [M+H]+  = {total+1.00728:.4f}\n"
                      f"→ [M+Na]+ = {total+22.98922:.4f}\n"
                      f"→ [M-H]-  = {total-1.00728:.4f}"),
                text_color="#1a3a6e")
            self.log(f"🧮 {formula} → masse exacte = {total:.4f} Da")

        ctk.CTkButton(win, text="Calculer", command=compute,
                      fg_color="#1a3a6e").pack(pady=5)

    def search_by_mass_range(self):
        """Recherche par masse neutre + adduct + ppm + RT."""
        if self.df is None:
            self.log("Aucun fichier charge"); return
        try:
            M = float(self.neutral_mass.get())
        except ValueError:
            self.log("Masse neutre invalide"); return
        try:
            ppm = max(float(self.ppm_tol.get()), 0.1)
        except ValueError:
            ppm = PPM_MAX
        try:
            rt_lo = float(self.rt_min.get())
            rt_hi = float(self.rt_max.get())
        except ValueError:
            rt_lo, rt_hi = 0.0, 99.0
        use_rt     = not (rt_lo <= 0.0 and rt_hi >= 99.0)
        adduct_sel = self.adduct_mode.get()
        all_mode   = (adduct_sel == "Tous les adducts")
        adducts    = list(self.ADDUCT_DELTAS.keys()) if all_mode else [adduct_sel]

        df, cols = self.filtered_df()
        df = df.copy()
        for c in cols:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
        df["mz_num"] = pd.to_numeric(df.get("mz", pd.Series(dtype=float)), errors="coerce")
        df["rt_num"] = pd.to_numeric(df.get("rt", pd.Series(dtype=float)), errors="coerce")
        milieux      = [self.get_milieu(c) for c in cols]

        self.text.delete("1.0", "end")
        rt_s = f"{rt_lo:.2f}-{rt_hi:.2f} min" if use_rt else "non filtre"
        self.text.insert("end",
            "RECHERCHE PAR MASSE NEUTRE + ADDUCT\n"
            + "=" * 45 + "\n"
            + f"  Masse neutre : {M:.4f} Da\n"
            + f"  Tolerance    : {ppm:.1f} ppm\n"
            + f"  Adduct(s)    : {adduct_sel}\n"
            + f"  RT           : {rt_s}\n"
            + f"  Dataset      : {len(df)} features\n\n"
            + "  mz theoriques calcules :\n"
        )
        for ad in adducts:
            mz_th = self.calc_mz(M, ad)
            tol   = mz_th * ppm / 1e6
            self.text.insert("end",
                f"    {ad:18s}  mz={mz_th:.4f}  [{mz_th-tol:.4f} - {mz_th+tol:.4f}]\n"
            )
        self.text.insert("end", "\n")

        rows_export = []
        total_found = 0

        for adduct in adducts:
            mz_th  = self.calc_mz(M, adduct)
            tol_da = mz_th * ppm / 1e6
            mask   = (df["mz_num"] >= mz_th - tol_da) & (df["mz_num"] <= mz_th + tol_da)
            if use_rt:
                mask = mask & (df["rt_num"] >= rt_lo) & (df["rt_num"] <= rt_hi)
            df_f = df[mask].copy()
            if len(df_f) == 0:
                continue
            df_f["_mx"] = df_f[cols].max(axis=1)
            df_f = df_f.sort_values("_mx", ascending=False)
            total_found += len(df_f)

            sep = "-" * 55
            self.text.insert("end",
                f"{sep}\n"
                + f"Adduct: {adduct}  |  mz={mz_th:.4f} Da  |  {len(df_f)} feature(s)\n"
                + f"{sep}\n"
            )

            for _, row in df_f.iterrows():
                try:    mz_v = float(row["mz_num"])
                except: mz_v = 0.0
                try:    rt_v = float(row.get("rt", 0))
                except: rt_v = 0.0

                ann_name, ann_src = self.get_mol_name_source(row)
                clean = (ann_name.replace("[BL] ","").replace("[GNPS] ","")
                                 .replace("[SIRIUS] ","").replace("[CLASS] ",""))
                is_unk  = ann_src == "Unknown"
                ints    = {self.get_milieu(c): float(row[c]) for c in cols}
                mx_val  = max(ints.values())
                mx_mil  = max(ints, key=ints.get)
                det     = [m for m, v in ints.items() if v > 0]
                n_mil   = len(det)
                spec    = ("Specifique" if n_mil==1 else
                           "Semi-spec"  if n_mil<=2 else "Ubiquitaire")
                formula = str(row.get("Sirius_molecularFormula",
                              row.get("molecular_formula","")))
                if formula in ["nan","","None"]: formula = "—"
                err_ppm = abs(mz_v - mz_th) / mz_th * 1e6
                icon    = "?" if is_unk else "V"
                tag     = f"[{ann_src}]" if not is_unk else "[INCONNU]"

                self.text.insert("end",
                    f"  {icon} {tag}  {clean}\n"
                    + f"     mz obs  : {mz_v:.4f} Da  (err: {err_ppm:.1f} ppm)\n"
                    + f"     mz theo : {mz_th:.4f} Da  ({adduct})\n"
                    + f"     RT      : {rt_v:.2f} min\n"
                    + f"     Formule : {formula}\n"
                    + f"     Milieu  : {mx_mil}  ->  {mx_val:.0f}\n"
                    + f"     Spec.   : {spec} ({n_mil} milieu(x))\n"
                    + f"     Detecte : {', '.join(det)}\n"
                    + "     Intens. :\n"
                )
                for mil in sorted(milieux, key=lambda m: ints.get(m,0), reverse=True):
                    v = ints.get(mil, 0)
                    if v > 0:
                        bar = chr(9608) * min(int(v / mx_val * 20), 20)
                        self.text.insert("end",
                            f"       {mil:12s} [{bar:<20}] {v:.0f}\n"
                        )
                self.text.insert("end", "\n")

                rows_export.append({
                    "Adduct":        adduct,
                    "mz theorique":  round(mz_th, 4),
                    "mz observe":    round(mz_v, 4),
                    "Erreur ppm":    round(err_ppm, 2),
                    "RT (min)":      round(rt_v, 2),
                    "Annotation":    clean,
                    "Source":        ann_src,
                    "Formule":       formula,
                    "Milieu max":    mx_mil,
                    "Intensite max": round(mx_val, 0),
                    "Nb milieux":    n_mil,
                    "Milieux":       ", ".join(det),
                    "Specificite":   spec,
                    "Masse neutre":  round(M, 4),
                    "Tol. ppm":      ppm,
                    **{f"Int_{m}": round(ints.get(m,0),0) for m in sorted(set(milieux))},
                })

        if total_found == 0:
            self.text.insert("end",
                "Aucune feature trouvee.\n\n"
                "Conseils :\n"
                "  -> Augmentez la tolerance ppm (ex: 20 ppm)\n"
                "  -> Desactivez 'Supprimer faibles signaux'\n"
                "  -> Essayez 'Tous les adducts'\n"
            )
            self.log("Aucun resultat")
            return

        n_ann = sum(1 for r in rows_export if r["Source"] != "Unknown")
        n_unk = sum(1 for r in rows_export if r["Source"] == "Unknown")
        self.log(f"Resultats : {total_found} features | {n_ann} annotees | {n_unk} inconnues")
        best  = sorted(rows_export, key=lambda r: r["Intensite max"], reverse=True)[0]
        self.log(
            f"Meilleure : mz={best['mz observe']} ({best['Adduct']}) "
            f"RT={best['RT (min)']} min | {best['Milieu max']} "
            f"({best['Intensite max']:.0f}) | err={best['Erreur ppm']:.1f} ppm"
        )

        result_df = pd.DataFrame(rows_export).sort_values("Intensite max", ascending=False)
        path = filedialog.asksaveasfilename(
            defaultextension=".xlsx",
            filetypes=[("Excel","*.xlsx"),("CSV","*.csv")],
            title=f"Masse {M:.4f} Da — {adduct_sel}"
        )
        if not path: return
        if path.endswith(".xlsx"):
            with pd.ExcelWriter(path, engine="openpyxl") as writer:
                result_df.to_excel(writer, sheet_name="Tous", index=False)
                for ad in adducts:
                    sub = result_df[result_df["Adduct"] == ad]
                    if len(sub) > 0:
                        sh = ad.replace("+","p").replace("-","m")\
                               .replace("[","").replace("]","")[:31]
                        sub.to_excel(writer, sheet_name=sh, index=False)
                precise = result_df[result_df["Erreur ppm"] < 5]
                if len(precise) > 0:
                    precise.to_excel(writer, sheet_name="Erreur_lt_5ppm", index=False)
            self.log(f"Export : {path}")
        elif path.endswith(".csv"):
            result_df.to_csv(path, index=False, sep=";")
            self.log(f"Export CSV : {path}")

    def load_file2(self):
        """Charge le deuxieme fichier (souche 2) pour comparaison."""
        path = filedialog.askopenfilename(
            title="Charger Souche 2",
            filetypes=[("Tous","*.csv *.cx *.cx2"),
                       ("CSV","*.csv"),("CX","*.cx"),("CX2","*.cx2")]
        )
        if not path: return
        if path.endswith(".csv"):
            self.df2 = pd.read_csv(path)
        elif path.endswith(".cx") or path.endswith(".cx2"):
            with open(path, "r", encoding="utf-8") as f2:
                data = json.load(f2)
            self.df2 = self.cx_to_dataframe(data)
        if self.df2 is not None:
            import os
            name = os.path.basename(path)
            self.df2_name.set(f"OK {name} ({len(self.df2)} features)")
            self.log(f"OK Souche 2 chargee : {name} | {len(self.df2)} features")
        else:
            self.df2_name.set("Erreur chargement souche 2")

    def _search_mass_in_df_cols(self, df_src, M, ppm, adducts,
                                 use_rt, rt_lo, rt_hi, cols):
        """
        Cherche une masse neutre dans un sous-ensemble de colonnes
        (filtrage par souche). Identique a _search_mass_in_df mais
        avec une liste de colonnes specifiee.
        """
        df = df_src.copy()
        if not cols:
            return []
        for c in cols:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
        df["mz_num"] = pd.to_numeric(
            df.get("mz", pd.Series(dtype=float)), errors="coerce")
        df["rt_num"]  = pd.to_numeric(
            df.get("rt", pd.Series(dtype=float)), errors="coerce")

        rows = []
        for adduct in adducts:
            mz_th  = self.calc_mz(M, adduct)
            tol_da = mz_th * ppm / 1e6
            mask   = ((df["mz_num"] >= mz_th - tol_da) &
                      (df["mz_num"] <= mz_th + tol_da))
            if use_rt:
                mask = mask & (df["rt_num"] >= rt_lo) & (df["rt_num"] <= rt_hi)
            df_f = df[mask].copy()
            if len(df_f) == 0:
                continue
            df_f["_mx"] = df_f[cols].max(axis=1)
            df_f = df_f.sort_values("_mx", ascending=False)

            for _, row in df_f.iterrows():
                try:    mz_v = float(row["mz_num"])
                except: mz_v = 0.0
                try:    rt_v = float(row.get("rt", 0))
                except: rt_v = 0.0
                ann_name, ann_src = self.get_mol_name_source(row)
                clean = (ann_name
                    .replace("[BL] ","").replace("[GNPS] ","")
                    .replace("[SIRIUS] ","").replace("[CLASS] ",""))
                ints     = {self.get_milieu(c): float(row[c]) for c in cols}
                mx_val   = max(ints.values()) if ints else 0
                mx_mil   = max(ints, key=ints.get) if ints else "—"
                detected = ", ".join([m for m, v in ints.items() if v > 0])
                err_ppm  = abs(mz_v - mz_th) / mz_th * 1e6 if mz_th > 0 else 0
                rows.append({
                    "adduct":      adduct,
                    "mz_obs":      round(mz_v, 4),
                    "err_ppm":     round(err_ppm, 2),
                    "rt":          round(rt_v, 2),
                    "name":        clean,
                    "source":      ann_src,
                    "max_mil":     mx_mil,
                    "max_val":     mx_val,
                    "detected":    detected,
                    "intensities": ints,
                })
        return rows

    def _search_mass_in_df(self, df_src, M, ppm, adducts, use_rt, rt_lo, rt_hi):
        """Cherche une masse neutre dans un dataframe donne. Retourne liste de dicts."""
        df = df_src.copy()
        cols = [c for c in df.columns if "Peak area" in c and "_QC_" not in c]
        if not cols:
            return []
        for c in cols:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
        df["mz_num"] = pd.to_numeric(
            df.get("mz", pd.Series(dtype=float)), errors="coerce")
        df["rt_num"]  = pd.to_numeric(
            df.get("rt", pd.Series(dtype=float)), errors="coerce")

        rows = []
        for adduct in adducts:
            mz_th  = self.calc_mz(M, adduct)
            tol_da = mz_th * ppm / 1e6
            mask   = ((df["mz_num"] >= mz_th - tol_da) &
                      (df["mz_num"] <= mz_th + tol_da))
            if use_rt:
                mask = mask & (df["rt_num"] >= rt_lo) & (df["rt_num"] <= rt_hi)
            df_f = df[mask].copy()
            if len(df_f) == 0:
                continue
            df_f["_mx"] = df_f[cols].max(axis=1)
            df_f = df_f.sort_values("_mx", ascending=False)

            for _, row in df_f.iterrows():
                try:    mz_v = float(row["mz_num"])
                except: mz_v = 0.0
                try:    rt_v = float(row.get("rt", 0))
                except: rt_v = 0.0
                ann_name, ann_src = self.get_mol_name_source(row)
                clean = (ann_name
                    .replace("[BL] ","").replace("[GNPS] ","")
                    .replace("[SIRIUS] ","").replace("[CLASS] ",""))
                ints     = {self.get_milieu(c): float(row[c]) for c in cols}
                mx_val   = max(ints.values()) if ints else 0
                mx_mil   = max(ints, key=ints.get) if ints else "—"
                detected = ", ".join([m for m, v in ints.items() if v > 0])
                err_ppm  = abs(mz_v - mz_th) / mz_th * 1e6 if mz_th > 0 else 0
                rows.append({
                    "adduct":      adduct,
                    "mz_obs":      round(mz_v, 4),
                    "err_ppm":     round(err_ppm, 2),
                    "rt":          round(rt_v, 2),
                    "name":        clean,
                    "source":      ann_src,
                    "max_mil":     mx_mil,
                    "max_val":     mx_val,
                    "detected":    detected,
                    "intensities": ints,
                })
        return rows

    def compare_two_strains(self):
        """
        Compare deux souches depuis le MEME fichier CX.
        Filtre les colonnes Peak area par souche1_sel et souche2_sel.
        Affiche cote a cote + tableau comparatif milieu par milieu.
        """
        if self.df is None:
            self.log("Chargez d'abord le fichier CX/CSV"); return

        s1 = self.strain1_sel.get()
        s2 = self.strain2_sel.get()

        if s1 == s2:
            self.log(f"Selectionnez deux souches differentes (actuellement {s1} vs {s2})")
            return
        if s1 == "ALL" or s2 == "ALL":
            self.log("Selectionnez des souches specifiques (pas ALL) pour la comparaison")
            return

        try:    M   = float(self.neutral_mass.get())
        except: self.log("Masse neutre invalide"); return
        try:    ppm = max(float(self.ppm_tol.get()), 0.1)
        except: ppm = PPM_MAX
        try:
            rt_lo = float(self.rt_min.get())
            rt_hi = float(self.rt_max.get())
        except:
            rt_lo, rt_hi = 0.0, 99.0
        use_rt     = not (rt_lo <= 0.0 and rt_hi >= 99.0)
        adduct_sel = self.adduct_mode.get()
        all_mode   = (adduct_sel == "Tous les adducts")
        adducts    = list(self.ADDUCT_DELTAS.keys()) if all_mode else [adduct_sel]

        self.text.delete("1.0", "end")
        rt_s = f"{rt_lo:.2f}-{rt_hi:.2f} min" if use_rt else "non filtre"
        self.text.insert("end",
            "COMPARAISON DEUX SOUCHES\n"
            + "=" * 55 + "\n"
            + f"  Masse neutre : {M:.4f} Da\n"
            + f"  Tolerance    : {ppm:.1f} ppm\n"
            + f"  Adduct(s)    : {adduct_sel}\n"
            + f"  RT           : {rt_s}\n\n"
            + "  mz theoriques :\n"
        )
        for ad in adducts:
            mz_th = self.calc_mz(M, ad)
            tol   = mz_th * ppm / 1e6
            self.text.insert("end",
                f"    {ad:18s}  mz={mz_th:.4f}  "
                f"[{mz_th-tol:.4f} - {mz_th+tol:.4f}]\n"
            )
        self.text.insert("end", "\n")

        # Filtrer le dataframe par souche
        all_cols = [c for c in self.df.columns if "Peak area" in c and "_QC_" not in c]
        cols1 = [c for c in all_cols if f"_{s1}(" in c]
        cols2 = [c for c in all_cols if f"_{s2}(" in c]

        if not cols1:
            self.log(f"Aucune colonne Peak area pour {s1}"); return
        if not cols2:
            self.log(f"Aucune colonne Peak area pour {s2}"); return

        self.log(f"Souche 1 ({s1}) : {len(cols1)} milieux")
        self.log(f"Souche 2 ({s2}) : {len(cols2)} milieux")

        # Chercher dans les deux sous-datasets
        res1 = self._search_mass_in_df_cols(self.df, M, ppm, adducts, use_rt, rt_lo, rt_hi, cols1)
        res2 = self._search_mass_in_df_cols(self.df, M, ppm, adducts, use_rt, rt_lo, rt_hi, cols2)

        # Afficher resultats
        for label, rows in [(f"SOUCHE 1 : {s1}", res1), (f"SOUCHE 2 : {s2}", res2)]:
            self.text.insert("end",
                "\n" + "=" * 55 + "\n"
                + f"  {label}\n"
                + "=" * 55 + "\n"
            )
            if not rows:
                self.text.insert("end", "  Aucune feature trouvee\n")
                continue
            for r in rows:
                icon = "V" if r["source"] != "Unknown" else "?"
                self.text.insert("end",
                    f"  {icon} [{r['adduct']}]  {r['name']}\n"
                    + f"     mz={r['mz_obs']:.4f} | err={r['err_ppm']:.1f} ppm | RT={r['rt']:.2f} min\n"
                    + f"     Milieu max : {r['max_mil']}  ->  {r['max_val']:.0f}\n"
                    + f"     Detecte    : {r['detected']}\n"
                    + "     Intensites :\n"
                )
                if r["intensities"]:
                    mx = max(r["intensities"].values())
                    if mx > 0:
                        for mil, v in sorted(r["intensities"].items(),
                                             key=lambda x: x[1], reverse=True):
                            if v > 0:
                                bar = chr(9608) * min(int(v / mx * 20), 20)
                                self.text.insert("end",
                                    f"       {mil:12s} [{bar:<20}] {v:.0f}\n"
                                )
                self.text.insert("end", "\n")

        # Tableau comparatif final
        self.text.insert("end",
            "\n" + "=" * 55 + "\n"
            + "  TABLEAU COMPARATIF FINAL\n"
            + "=" * 55 + "\n"
        )
        best1 = max(res1, key=lambda r: r["max_val"]) if res1 else None
        best2 = max(res2, key=lambda r: r["max_val"]) if res2 else None
        v1    = best1["max_val"] if best1 else 0
        v2    = best2["max_val"] if best2 else 0

        self.text.insert("end",
            f"  Souche 1 : {v1:.0f}  ({best1['max_mil'] if best1 else 'absent'})\n"
            + f"  Souche 2 : {v2:.0f}  ({best2['max_mil'] if best2 else 'absent'})\n"
        )

        if v1 > 0 and v2 > 0:
            ratio  = max(v1, v2) / max(min(v1, v2), 1)
            winner = "Souche 1" if v1 > v2 else "Souche 2"
            self.text.insert("end",
                f"  Ratio    : {ratio:.1f}x ({winner} produit plus)\n"
            )
            if best1["max_mil"] == best2["max_mil"]:
                self.text.insert("end",
                    f"  Milieu optimal identique : {best1['max_mil']}\n"
                )
            else:
                self.text.insert("end",
                    f"  Milieu Souche 1 : {best1['max_mil']}\n"
                    + f"  Milieu Souche 2 : {best2['max_mil']}\n"
                    + "  -> Milieux inducteurs differents entre les deux souches\n"
                )
        elif v1 > 0:
            self.text.insert("end",
                "  -> Molecule presente uniquement chez Souche 1\n")
        elif v2 > 0:
            self.text.insert("end",
                "  -> Molecule presente uniquement chez Souche 2\n")
        else:
            self.text.insert("end", "  -> Molecule absente des deux souches\n")

        # Comparaison milieu par milieu — alignement par numero de milieu
        if best1 and best2:
            import re as _re

            def milieu_num(m):
                """Extrait le numero du milieu : A33(3) -> 3"""
                match = _re.search(r"\((\d+)\)", m)
                return int(match.group(1)) if match else 0

            # Construire dicts numero -> intensite pour chaque souche
            nums1 = {milieu_num(m): (m, v)
                     for m, v in best1["intensities"].items()}
            nums2 = {milieu_num(m): (m, v)
                     for m, v in best2["intensities"].items()}
            all_nums = sorted(set(list(nums1.keys()) + list(nums2.keys())))

            self.text.insert("end", "\n  Comparaison par milieu (aligne par numero) :\n")
            self.text.insert("end",
                f"  {chr(78):>3s}  {s1:>12s}  {s2:>12s}  {chr(83)+"1 intens":>12s}  {chr(83)+"2 intens":>12s}  Ratio\n"
                + "  " + "-" * 70 + "\n"
            )
            for n in all_nums:
                m1_name, v_1 = nums1.get(n, ("absent", 0))
                m2_name, v_2 = nums2.get(n, ("absent", 0))
                if v_1 > 0 or v_2 > 0:
                    ratio_m = (f"{max(v_1,v_2)/max(min(v_1,v_2),1):.1f}x"
                               if v_1 > 0 and v_2 > 0 else
                               f"{s1} seul" if v_1 > 0 else f"{s2} seul")
                    self.text.insert("end",
                        f"  ({n})  {m1_name:>12s}  {m2_name:>12s}  "
                        f"{v_1:>12.0f}  {v_2:>12.0f}  {ratio_m}\n"
                    )
        self.log(f"Comparaison : S1={v1:.0f} vs S2={v2:.0f}")

        # Export Excel
        all_rows = []
        for lbl, rows in [("Souche 1", res1), ("Souche 2", res2)]:
            for r in rows:
                row = {
                    "Souche": lbl, "Adduct": r["adduct"],
                    "mz_obs": r["mz_obs"], "err_ppm": r["err_ppm"],
                    "RT": r["rt"], "Annotation": r["name"],
                    "Source": r["source"], "Milieu_max": r["max_mil"],
                    "Intensite_max": r["max_val"], "Milieux": r["detected"]
                }
                row.update({f"Int_{k}": v for k, v in r["intensities"].items()})
                all_rows.append(row)

        if not all_rows:
            return

        result_df = pd.DataFrame(all_rows)
        path = filedialog.asksaveasfilename(
            defaultextension=".xlsx",
            filetypes=[("Excel","*.xlsx"),("CSV","*.csv")],
            title=f"Comparaison {s1} vs {s2} — M={M:.4f} Da"
        )
        if not path: return

        if path.endswith(".xlsx"):
            with pd.ExcelWriter(path, engine="openpyxl") as writer:
                result_df.to_excel(writer, sheet_name="Comparaison", index=False)
                # Feuille milieu par milieu
                if best1 and best2:
                    import re as _re2
                    def mn(m):
                        match = _re2.search(r"\((\d+)\)", m)
                        return int(match.group(1)) if match else 0
                    nums1x = {mn(m): (m, v) for m, v in best1["intensities"].items()}
                    nums2x = {mn(m): (m, v) for m, v in best2["intensities"].items()}
                    all_nx  = sorted(set(list(nums1x.keys()) + list(nums2x.keys())))
                    comp_rows = []
                    for n in all_nx:
                        m1n, v_1 = nums1x.get(n, ("absent", 0))
                        m2n, v_2 = nums2x.get(n, ("absent", 0))
                        ratio_m  = (round(max(v_1,v_2)/max(min(v_1,v_2),1), 2)
                                    if v_1 > 0 and v_2 > 0 else None)
                        comp_rows.append({
                            "Milieu_N":       n,
                            f"{s1}_milieu":   m1n,
                            f"{s2}_milieu":   m2n,
                            f"{s1}_intensite": round(v_1, 0),
                            f"{s2}_intensite": round(v_2, 0),
                            "Ratio":          ratio_m,
                            "Gagnant":        (s1 if v_1 > v_2 else
                                               s2 if v_2 > v_1 else "Egal")
                        })
                    pd.DataFrame(comp_rows).to_excel(
                        writer, sheet_name="Par_milieu", index=False)
                for lbl, sname in [("Souche 1", s1), ("Souche 2", s2)]:
                    sub = result_df[result_df["Souche"] == lbl]
                    if len(sub) > 0:
                        sh = sname[:31]
                        sub.to_excel(writer, sheet_name=sh, index=False)
            self.log(f"Export : {path}")
        elif path.endswith(".csv"):
            result_df.to_csv(path, index=False, sep=";")
            self.log(f"Export CSV : {path}")

    def export_molecules_by_strain(self):
        """Affiche les molécules détectées par souche et par milieu."""
        if self.df is None: return
        self.text.delete("1.0", "end")
        df, cols = self.filtered_df()
        strains  = self.detect_strains()
        for strain in strains:
            self.text.insert("end", f"\n{'='*16} {strain} {'='*16}\n\n")
            strain_cols = [c for c in cols if f"_{strain}(" in c]
            for _, row in df.iterrows():
                txt = ""; found = False
                for c in strain_cols:
                    val = row[c]
                    if val > 0:
                        found = True
                        txt += f"  {c} : {val:.2f}\n"
                if found:
                    self.text.insert("end",
                        f"{row['mol']}\n{txt}\n{'─'*40}\n\n")
        self.log("✅ Molécules par souche affichées")

    def top_biomarkers(self):
        if self.df is None: return
        self.text.delete("1.0", "end")
        df, _ = self.filtered_df()
        df = df.sort_values("max_signal", ascending=False).head(20)
        for _, row in df.iterrows():
            self.text.insert("end", f"{row['mol']} | {row['max_signal']:.2f}\n")
        self.log("✅ Top biomarqueurs affichés")

    def export_bioactive_table(self):
        if self.df is None:
            self.log("⚠️ Aucun fichier chargé"); return
        self.text.delete("1.0", "end")
        df, cols = self.filtered_df()
        df = df.copy()
        for c in cols:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
        if len(df) == 0:
            self.log("⚠️ Aucune donnée après filtrage"); return

        names_sources  = df.apply(self.get_mol_name_source, axis=1)
        df["mol_name"] = [x[0] for x in names_sources]
        df["source"]   = [x[1] for x in names_sources]
        milieux        = [self.get_milieu(c) for c in cols]

        rows = []
        for _, row in df.iterrows():
            intensities = {self.get_milieu(c): float(row[c]) for c in cols}
            max_val     = max(intensities.values())
            max_milieu  = max(intensities, key=intensities.get)
            detected_in = [m for m, v in intensities.items() if v > 0]
            specificity = ("Spécifique" if len(detected_in)==1 else
                           "Semi-spécifique" if len(detected_in)<=2 else "Ubiquitaire")
            r = {
                "Molécule":    row["mol_name"].replace("[GNPS] ","").replace("[SIRIUS] ","")
                                              .replace("[CLASS] ","").replace("[BL] ",""),
                "Source":      row["source"],
                "m/z":         row.get("mz",""),
                "RT (min)":    row.get("rt",""),
                "Formule":     row.get("Sirius_molecularFormula",
                               row.get("molecular_formula","")),
                "Milieu max":  max_milieu,
                "Intensité max": max_val,
                "Nb milieux":  len(detected_in),
                "Milieux":     ", ".join(detected_in),
                "Spécificité": specificity,
            }
            for mil, val in intensities.items():
                r[f"Int_{mil}"] = val
            rows.append(r)

        result_df = pd.DataFrame(rows).sort_values("Intensité max", ascending=False)
        for _, row in result_df.iterrows():
            self.text.insert("end",
                f"{'─'*55}\n{row['Molécule']}\n"
                f"Source:{row['Source']} | m/z:{row['m/z']} | RT:{row['RT (min)']} min\n"
                f"Milieu max:{row['Milieu max']} ({row['Intensité max']:.0f})\n"
                f"Spécificité:{row['Spécificité']} ({row['Nb milieux']} milieux)\n\n"
            )

        path = filedialog.asksaveasfilename(
            defaultextension=".xlsx",
            filetypes=[("Excel","*.xlsx"),("CSV","*.csv")],
            title="Exporter bioactifs"
        )
        if not path: return
        if path.endswith(".xlsx"):
            with pd.ExcelWriter(path, engine="openpyxl") as writer:
                result_df.to_excel(writer, sheet_name="Tous", index=False)
                result_df[result_df["Spécificité"]=="Spécifique"].to_excel(
                    writer, sheet_name="Spécifiques", index=False)
            self.log(f"✅ Export Excel : {path}")
        elif path.endswith(".csv"):
            result_df.to_csv(path, index=False, sep=";")
            self.log(f"✅ Export CSV : {path}")
        self.log(f"📊 Total : {len(result_df)} molécules")

    def export_unknown_masses(self):
        if self.df is None:
            self.log("⚠️ Aucun fichier chargé"); return
        df, cols = self.filtered_df()
        df = df.copy()
        for c in cols:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
        if len(df) == 0:
            self.log("⚠️ Aucune donnée"); return

        names_sources  = df.apply(self.get_mol_name_source, axis=1)
        df["mol_name"] = [x[0] for x in names_sources]
        df["source"]   = [x[1] for x in names_sources]
        milieux        = [self.get_milieu(c) for c in cols]
        df_unknown     = df[df["source"] == "Unknown"].copy()

        self.log(f"Non annotées : {len(df_unknown)}")
        if len(df_unknown) == 0:
            self.log("✅ Toutes annotées !"); return

        rows = []
        for _, row in df_unknown.iterrows():
            try:    mz = float(row.get("mz", 0))
            except: mz = 0
            try:    rt = float(row.get("rt", 0))
            except: rt = 0
            intensities = {self.get_milieu(c): float(row[c]) for c in cols}
            max_val     = max(intensities.values())
            max_milieu  = max(intensities, key=intensities.get)
            detected_in = [m for m, v in intensities.items() if v > 0]
            adduct      = str(row.get("adduct","[M+H]+"))
            neutral_mass = round(mz - 1.00728, 4) if "M+H" in adduct or adduct=="" \
                           else round(mz - 22.98922, 4) if "M+Na" in adduct \
                           else round(mz + 1.00728, 4) if "M-H" in adduct \
                           else round(mz - 1.00728, 4)
            rows.append({
                "m/z":           round(mz, 4),
                "RT (min)":      round(rt, 2),
                "Formule SIRIUS":str(row.get("Sirius_molecularFormula","Non déterminée")),
                "Masse neutre":  neutral_mass,
                "Milieu max":    max_milieu,
                "Intensité max": round(max_val, 0),
                "Nb milieux":    len(detected_in),
                "Milieux":       ", ".join(detected_in),
                "Priorité":      ("HAUTE" if max_val>1e5 and len(detected_in)<=2
                                  else "MOYENNE" if max_val>1e4 else "FAIBLE"),
                "Lien PubChem":  f"https://pubchem.ncbi.nlm.nih.gov/#query={neutral_mass}",
                "Lien LOTUS":    f"https://lotus.naturalproducts.net/search/simple?query={neutral_mass}",
                "Lien NP Atlas": f"https://www.npatlas.org/search/basic?query={neutral_mass}",
            })

        result_df = pd.DataFrame(rows).sort_values("Intensité max", ascending=False)
        self.text.delete("1.0", "end")
        for _, row in result_df[result_df["Priorité"]=="HAUTE"].iterrows():
            self.text.insert("end",
                f"{'─'*50}\nm/z:{row['m/z']} | RT:{row['RT (min)']} min\n"
                f"Formule:{row['Formule SIRIUS']}\n"
                f"Milieu:{row['Milieu max']} ({row['Intensité max']:.0f})\n"
                f"LOTUS  : {row['Lien LOTUS']}\n"
                f"PubChem: {row['Lien PubChem']}\n\n"
            )
        path = filedialog.asksaveasfilename(
            defaultextension=".xlsx",
            filetypes=[("Excel","*.xlsx"),("CSV","*.csv")]
        )
        if not path: return
        if path.endswith(".xlsx"):
            with pd.ExcelWriter(path, engine="openpyxl") as writer:
                result_df.to_excel(writer, sheet_name="Toutes inconnues", index=False)
                result_df[result_df["Priorité"]=="HAUTE"].to_excel(
                    writer, sheet_name="Priorité HAUTE", index=False)
            self.log(f"✅ Export : {path}")

    # ─────────────────────────────────────────────────
    # ✅ SPECTRES MS/MS — CHARGEMENT MGF + AFFICHAGE
    # ─────────────────────────────────────────────────

    def load_mgf(self):
        """
        Charge un fichier MGF (MZmine / GNPS / SIRIUS export).
        Parse tous les spectres et les indexe par (mz, rt) pour
        pouvoir les retrouver rapidement depuis les features du CX.
        """
        path = filedialog.askopenfilename(
            filetypes=[("MGF", "*.mgf"), ("MSP", "*.msp"), ("Tous", "*.mgf *.msp")],
            title="Charger fichier spectres MS/MS (.mgf ou .msp)"
        )
        if not path:
            return

        self.mgf_spectra = []   # liste de dicts par spectre
        self.mgf_path    = path

        try:
            if path.lower().endswith(".mgf"):
                self.mgf_spectra = self._parse_mgf(path)
            elif path.lower().endswith(".msp"):
                self.mgf_spectra = self._parse_msp(path)
            self.log(f"✅ MGF/MSP chargé : {len(self.mgf_spectra)} spectres  ← {path}")
            # Résumé
            mz_vals = [s.get("pepmass", 0) for s in self.mgf_spectra]
            self.log(f"   m/z range : {min(mz_vals):.3f} – {max(mz_vals):.3f}")
        except Exception as e:
            self.log(f"❌ Erreur chargement MGF : {e}")

    def _parse_mgf(self, path: str) -> list:
        """Parse un fichier .mgf et retourne une liste de spectres."""
        spectra  = []
        current  = {}
        peaks    = []
        in_peaks = False

        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if line == "BEGIN IONS":
                    current  = {}
                    peaks    = []
                    in_peaks = False
                elif line == "END IONS":
                    current["peaks"] = peaks
                    spectra.append(current)
                elif "=" in line and not in_peaks:
                    key, _, val = line.partition("=")
                    key = key.strip().upper()
                    val = val.strip()
                    if key == "PEPMASS":
                        # PEPMASS peut être "mz" ou "mz intensity"
                        parts = val.split()
                        current["pepmass"] = float(parts[0])
                        if len(parts) > 1:
                            try:
                                current["precursor_int"] = float(parts[1])
                            except ValueError:
                                pass
                    elif key == "RTINSECONDS":
                        current["rt"] = float(val) / 60.0   # → minutes
                    elif key in ("RTINMINUTES", "RT", "RETENTION_TIME"):
                        current["rt"] = float(val)
                    elif key == "CHARGE":
                        current["charge"] = val
                    elif key in ("SCANS", "SCAN", "FEATURE_ID", "SPECTRUMID",
                                 "SPECTRUM_ID", "ID"):
                        current["scan_id"] = val
                    elif key in ("NAME", "TITLE", "COMPOUND_NAME"):
                        current["name"] = val
                    elif key in ("MSLEVEL", "MS_LEVEL"):
                        current["mslevel"] = val
                    else:
                        current[key.lower()] = val
                else:
                    # ligne de pic : "mz\tintensité" ou "mz intensité"
                    parts = line.replace(",", ".").split()
                    if len(parts) >= 2:
                        try:
                            peaks.append((float(parts[0]), float(parts[1])))
                            in_peaks = True
                        except ValueError:
                            pass
        return spectra

    def _parse_msp(self, path: str) -> list:
        """Parse un fichier .msp (NIST/MZmine format) → même structure que MGF."""
        spectra = []
        current = {}
        peaks   = []
        reading_peaks = False

        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    if current:
                        current["peaks"] = peaks
                        spectra.append(current)
                        current = {}
                        peaks   = []
                        reading_peaks = False
                    continue
                if reading_peaks:
                    parts = line.replace(",", ".").split()
                    if len(parts) >= 2:
                        try:
                            peaks.append((float(parts[0]), float(parts[1])))
                        except ValueError:
                            pass
                elif ":" in line:
                    key, _, val = line.partition(":")
                    key = key.strip().upper()
                    val = val.strip()
                    if key == "NAME":
                        current["name"] = val
                    elif key in ("PRECURSORMZ", "PRECURSOR_MZ"):
                        try: current["pepmass"] = float(val)
                        except ValueError: pass
                    elif key in ("RETENTIONTIME", "RT"):
                        try: current["rt"] = float(val)
                        except ValueError: pass
                    elif key == "NUM PEAKS":
                        reading_peaks = True
                    else:
                        current[key.lower()] = val

        if current:   # dernier spectre sans ligne vide finale
            current["peaks"] = peaks
            spectra.append(current)
        return spectra

    def _find_spectrum(self, mz_target: float, rt_target: float,
                       ppm_tol: float = 10.0, rt_tol: float = 0.3,
                       feature_id: str = None) -> dict | None:
        """
        4 stratégies en cascade pour ne jamais rater un spectre :

        1. Feature ID exact  → SCANS= dans le MGF (le plus fiable)
        2. m/z + RT stricts  → ppm_tol + rt_tol
        3. m/z + RT relâchés → ppm_tol×3 + rt_tol×3
        4. m/z seul          → ppm_tol×2 (si RT absent du MGF)
        """
        if not hasattr(self, "mgf_spectra") or not self.mgf_spectra:
            return None

        # Stratégie 1 : Feature ID
        if feature_id is not None:
            fid = str(feature_id).strip()
            for sp in self.mgf_spectra:
                if str(sp.get("scan_id", "")).strip() == fid:
                    return sp

        if mz_target <= 0:
            return None

        best = None; best_dp = float("inf"); best_s = 99

        for sp in self.mgf_spectra:
            mz_sp = sp.get("pepmass", 0)
            if mz_sp <= 0:
                continue
            ppm_err = abs(mz_sp - mz_target) / mz_target * 1e6
            rt_sp   = sp.get("rt", None)

            # Stratégie 2 : strict
            if ppm_err <= ppm_tol and rt_sp is not None and rt_target > 0:
                rt_err = abs(rt_sp - rt_target)
                if rt_err <= rt_tol:
                    dp = ppm_err + rt_err * 10
                    if dp < best_dp or best_s > 2:
                        best_dp = dp; best = sp; best_s = 2
                    continue

            # Stratégie 3 : relâché
            if ppm_err <= ppm_tol * 3 and rt_sp is not None and rt_target > 0:
                rt_err = abs(rt_sp - rt_target)
                if rt_err <= rt_tol * 3:
                    dp = ppm_err * 2 + rt_err * 5
                    if dp < best_dp or best_s > 3:
                        best_dp = dp; best = sp; best_s = 3
                    continue

            # Stratégie 4 : m/z seul
            if ppm_err <= ppm_tol * 2:
                dp = ppm_err
                if dp < best_dp or best_s > 4:
                    best_dp = dp; best = sp; best_s = 4

        return best

    def _get_feature_id(self, row) -> str | None:
        """Extrait le Feature ID MZmine d'une ligne de feature table."""
        for col in ("row ID", "id", "ID", "feature_id",
                    "feature ID", "row_id", "rowid", "Index"):
            val = row.get(col, None)
            if val is not None and str(val).strip() not in ("", "nan"):
                try:
                    return str(int(float(str(val).strip())))
                except Exception:
                    return str(val).strip()
        try:
            return str(int(row.name))
        except Exception:
            return None

    # ──────────────────────────────────────────────────────
    # MODE 1 — Recherche manuelle par nom / m/z (spectre seul)
    # ──────────────────────────────────────────────────────

    def show_spectrum_manual(self):
        """
        MODE 1 : recherche par nom partiel, m/z, ou feature_id.
        Utilise les 4 stratégies de _find_spectrum pour ne jamais
        rater un spectre à cause d'une tolérance trop stricte.
        Affiche un diagnostic complet dans le log.
        """
        if not hasattr(self, "mgf_spectra") or not self.mgf_spectra:
            self.log("⚠️ Chargez d'abord un fichier MGF (bouton '📥 Charger MGF')")
            return
        if self.df is None:
            self.log("⚠️ Chargez d'abord un fichier CX/CSV"); return

        kw = self.search_text.get().strip()
        if not kw:
            self.log("⚠️ Saisissez un nom, m/z ou feature_id dans 'Recherche molécule'")
            return

        df, cols = self.filtered_df()
        if len(df) == 0:
            self.log("⚠️ Aucune molécule après filtrage"); return

        df = df.copy()
        for c in cols:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
        df["max_signal"] = df[cols].max(axis=1)
        df["mol"]        = df.apply(self.molecule_name, axis=1)

        # ── Recherche dans la feature table ──────────────────────────
        # 1. Par nom (partiel, insensible à la casse)
        mask_name = df["mol"].astype(str).str.lower().str.contains(
            kw.lower(), na=False)

        # Chercher aussi dans toutes les colonnes d'annotation
        for ann_col in ("library_compound_name", "Sirius_name",
                        "compound_name", "annotation", "Name"):
            if ann_col in df.columns:
                mask_name |= df[ann_col].astype(str).str.lower().str.contains(
                    kw.lower(), na=False)

        # 2. Par m/z
        try:
            mz_query = float(kw)
            mask_mz  = (pd.to_numeric(df.get("mz", pd.Series()),
                                       errors="coerce") - mz_query).abs() < 0.05
        except ValueError:
            mask_mz = pd.Series([False] * len(df), index=df.index)

        # 3. Par Feature ID (numéro entier)
        mask_id = pd.Series([False] * len(df), index=df.index)
        for id_col in ("row ID", "id", "ID", "feature_id", "feature ID"):
            if id_col in df.columns:
                mask_id |= df[id_col].astype(str).str.strip() == kw.strip()

        mask = mask_name | mask_mz | mask_id
        hits = df[mask]

        if len(hits) == 0:
            self.log(f"⚠️ '{kw}' introuvable dans la feature table")
            self.log("   → Essayez : nom partiel (ex: 'ecto'), m/z (ex: '261.1') ou feature_id (ex: '1234')")
            return

        if len(hits) > 1:
            self.log(f"ℹ️ {len(hits)} features correspondent à '{kw}' — la plus intense sera utilisée :")
            for _, h in hits.nlargest(min(5, len(hits)), "max_signal").iterrows():
                fid = self._get_feature_id(h)
                self.log(f"   • {str(h['mol'])[:50]}  m/z={h.get('mz','?')}  "
                         f"RT={h.get('rt','?')}  ID={fid}  Int={h['max_signal']:.0f}")

        row      = hits.nlargest(1, "max_signal").iloc[0]
        try:    mz = float(row.get("mz", 0))
        except: mz = 0
        try:    rt = float(row.get("rt", 0))
        except: rt = 0
        mol_name   = str(row["mol"])
        feature_id = self._get_feature_id(row)

        self.log(f"\n🔍 Recherche spectre pour : {mol_name[:60]}")
        self.log(f"   m/z={mz:.4f}  RT={rt:.2f} min  FeatureID={feature_id}")

        sp = self._find_spectrum(mz, rt, feature_id=feature_id)

        if sp is None:
            self.log(f"❌ Aucun spectre trouvé — diagnostic :")
            # Montrer les 3 spectres MGF les plus proches pour aider
            candidates = []
            for s in self.mgf_spectra:
                mz_s = s.get("pepmass", 0)
                if mz_s <= 0: continue
                ppm = abs(mz_s - mz) / mz * 1e6 if mz > 0 else 999
                candidates.append((ppm, s))
            candidates.sort(key=lambda x: x[0])
            self.log(f"   Les 3 spectres MGF les plus proches en m/z :")
            for ppm_e, s in candidates[:3]:
                self.log(f"   • m/z={s.get('pepmass',0):.4f}  "
                         f"RT={s.get('rt','?')}  "
                         f"ID={s.get('scan_id','?')}  "
                         f"Δppm={ppm_e:.1f}")
            self.log("   → Conseil : vérifiez que le MGF chargé correspond bien à ce dataset")
            return

        # Stratégie utilisée (pour info dans le log)
        strat_mz  = sp.get("pepmass", 0)
        strat_rt  = sp.get("rt", "?")
        strat_id  = sp.get("scan_id", "?")
        ppm_found = abs(strat_mz - mz) / mz * 1e6 if mz > 0 else 0
        self.log(f"✅ Spectre trouvé → ID={strat_id}  "
                 f"m/z={strat_mz:.4f} (Δ{ppm_found:.1f} ppm)  "
                 f"RT={strat_rt}  {len(sp.get('peaks',[]))} fragments")

        sp_data = {
            "name":       mol_name,
            "mz":         mz,
            "rt":         rt,
            "peaks":      sp.get("peaks", []),
            "scan_id":    strat_id,
            "max_signal": float(row["max_signal"]),
            "formula":    str(row.get("Sirius_molecularFormula",
                              row.get("molecular_formula", ""))),
            "npc_class":  str(row.get("NPC#class", "")),
        }
        self._draw_single_spectrum(sp_data, large=True)

    # ──────────────────────────────────────────────────────
    # MODE 2 — Liste cliquable des molécules filtrées (popup)
    # ──────────────────────────────────────────────────────

    def show_spectrum_picker(self):
        """
        MODE 2 : ouvre une fenêtre popup avec la liste des molécules
        intéressantes (après filtrage). Un clic sur une ligne affiche
        immédiatement son spectre MS/MS en grand.
        """
        if not hasattr(self, "mgf_spectra") or not self.mgf_spectra:
            self.log("⚠️ Chargez d'abord un fichier MGF (bouton '📥 Charger MGF')")
            return
        if self.df is None:
            self.log("⚠️ Chargez d'abord un fichier CX/CSV"); return

        df, cols = self.filtered_df()
        if len(df) == 0:
            self.log("⚠️ Aucune molécule après filtrage"); return

        df = df.copy()
        for c in cols:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
        df["max_signal"] = df[cols].max(axis=1)
        df["mol"]        = df.apply(self.molecule_name, axis=1)
        top_n  = int(self.top_n.get())
        df_top = df.nlargest(top_n, "max_signal").reset_index(drop=True)

        # ── Construire la liste avec statut spectre disponible ──
        mol_list = []
        for _, row in df_top.iterrows():
            try:    mz = float(row.get("mz", 0))
            except: mz = 0
            try:    rt = float(row.get("rt", 0))
            except: rt = 0
            sp       = self._find_spectrum(mz, rt,
                           feature_id=self._get_feature_id(row))
            has_spec = sp is not None and len(sp.get("peaks", [])) > 0
            mol_list.append({
                "name":       str(row["mol"]),
                "mz":         mz,
                "rt":         rt,
                "max_signal": float(row["max_signal"]),
                "formula":    str(row.get("Sirius_molecularFormula",
                                  row.get("molecular_formula", ""))),
                "npc_class":  str(row.get("NPC#class", "")),
                "has_spec":   has_spec,
                "sp":         sp,
                "feature_id": self._get_feature_id(row),
            })

        n_avail = sum(1 for m in mol_list if m["has_spec"])
        self.log(f"\n📋 Picker ouvert — {len(mol_list)} molécules, "
                 f"{n_avail} avec spectre MS/MS disponible")

        # ── Fenêtre popup Tkinter ──
        import tkinter as tk

        popup = tk.Toplevel(self)
        popup.title(f"🔬 Sélecteur de spectres MS/MS — Top {top_n} molécules")
        popup.geometry("860x600")
        popup.resizable(True, True)

        # Barre de recherche dans le picker
        search_frame = tk.Frame(popup)
        search_frame.pack(fill="x", padx=8, pady=(8, 0))
        tk.Label(search_frame, text="Filtrer :").pack(side="left")
        picker_search = tk.StringVar()
        search_entry  = tk.Entry(search_frame, textvariable=picker_search, width=40)
        search_entry.pack(side="left", padx=6)
        tk.Label(
            search_frame,
            text="✅ = spectre disponible   ✗ = non trouvé dans MGF",
            fg="#555"
        ).pack(side="left", padx=12)

        # Listbox + scrollbar
        list_frame = tk.Frame(popup)
        list_frame.pack(fill="both", expand=True, padx=8, pady=6)

        scrollbar = tk.Scrollbar(list_frame)
        scrollbar.pack(side="right", fill="y")

        listbox = tk.Listbox(
            list_frame,
            yscrollcommand=scrollbar.set,
            font=("Courier", 10),
            selectbackground="#1a6b3c",
            selectforeground="white",
            activestyle="dotbox",
            height=22,
        )
        listbox.pack(fill="both", expand=True)
        scrollbar.config(command=listbox.yview)

        # Indices pour garder la correspondance liste filtrée ↔ mol_list
        visible_indices = []

        def refresh_list(*_):
            kw = picker_search.get().lower().strip()
            listbox.delete(0, "end")
            visible_indices.clear()
            for i, m in enumerate(mol_list):
                if kw and kw not in m["name"].lower():
                    continue
                icon  = "✅" if m["has_spec"] else "✗ "
                label = (f"{icon}  {m['name'][:45]:<45}  "
                         f"m/z={m['mz']:>10.4f}  RT={m['rt']:>5.2f}  "
                         f"Int={m['max_signal']:>12.0f}")
                listbox.insert("end", label)
                # Couleur ligne
                color = "#d4edda" if m["has_spec"] else "#f8d7da"
                listbox.itemconfig("end", bg=color)
                visible_indices.append(i)

        picker_search.trace_add("write", refresh_list)
        refresh_list()   # remplissage initial

        # Barre d'info en bas
        info_var = tk.StringVar(value="← Cliquez sur une molécule pour afficher son spectre")
        info_lbl = tk.Label(popup, textvariable=info_var, fg="#1a6b3c",
                            font=("Helvetica", 10, "bold"), anchor="w")
        info_lbl.pack(fill="x", padx=10, pady=(0, 4))

        def on_select(event=None):
            sel = listbox.curselection()
            if not sel:
                return
            idx = visible_indices[sel[0]]
            m   = mol_list[idx]
            info_var.set(f"Chargement spectre : {m['name'][:60]}…")
            popup.update_idletasks()

            if not m["has_spec"]:
                info_var.set(f"✗ Pas de spectre dans le MGF pour : {m['name'][:50]}")
                return

            sp_data = {
                "name":       m["name"],
                "mz":         m["mz"],
                "rt":         m["rt"],
                "peaks":      m["sp"].get("peaks", []),
                "scan_id":    m["sp"].get("scan_id", "?"),
                "max_signal": m["max_signal"],
                "formula":    m["formula"],
                "npc_class":  m["npc_class"],
            }
            info_var.set(f"✅ Spectre affiché : {m['name'][:55]}")
            self._draw_single_spectrum(sp_data, large=True)

        listbox.bind("<Double-Button-1>", on_select)
        listbox.bind("<Return>",          on_select)

        btn_frame = tk.Frame(popup)
        btn_frame.pack(pady=(0, 8))
        tk.Button(
            btn_frame, text="🔬 Afficher spectre sélectionné",
            command=on_select,
            bg="#1b4332", fg="white", font=("Helvetica", 10, "bold"),
            padx=14, pady=5
        ).pack(side="left", padx=6)
        tk.Button(
            btn_frame, text="Fermer",
            command=popup.destroy,
            padx=10, pady=5
        ).pack(side="left", padx=6)

    # ──────────────────────────────────────────────────────
    # NOYAU COMMUN — Dessin d'un spectre unique en grand
    # ──────────────────────────────────────────────────────

    def _draw_single_spectrum(self, sp_data: dict, large: bool = True):
        """
        Dessine UN spectre MS/MS seul, en grand, avec :
        - Barres colorées (rouge=base, orange=moyen, bleu=faible)
        - Annotation des 10 pics les plus intenses
        - Calcul et affichage des pertes de neutres principales
        - Infos molécule en titre (nom, m/z, RT, formule, classe)
        """
        peaks = sp_data.get("peaks", [])
        if not peaks:
            self.log(f"⚠️ Spectre vide pour {sp_data.get('name','?')}")
            return

        mz_arr  = np.array([p[0] for p in peaks])
        int_arr = np.array([p[1] for p in peaks])
        if int_arr.max() > 0:
            int_arr = int_arr / int_arr.max() * 100.0

        fig, ax = plt.subplots(figsize=(13, 5) if large else (6, 3))

        colors = ["#c0392b" if i >= 75 else
                  "#e67e22" if i >= 25 else
                  "#3498db" for i in int_arr]
        ax.vlines(mz_arr, 0, int_arr, colors=colors, linewidth=1.2)
        ax.axhline(0, color="black", linewidth=0.6)

        # Annoter top 10 pics
        n_annot  = min(10, len(mz_arr))
        top_idx  = np.argsort(int_arr)[-n_annot:][::-1]
        precursor = sp_data["mz"]

        for i in top_idx:
            loss = precursor - mz_arr[i]
            loss_str = f"\n(−{loss:.1f})" if 1 < loss < precursor * 0.95 else ""
            ax.annotate(
                f"{mz_arr[i]:.2f}{loss_str}",
                xy=(mz_arr[i], int_arr[i]),
                xytext=(0, 5), textcoords="offset points",
                fontsize=7.5, ha="center", va="bottom", color="#2c3e50",
                fontweight="bold" if int_arr[i] >= 75 else "normal",
            )

        # Ligne précurseur
        ax.axvline(precursor, color="#27ae60", linewidth=1.5,
                   linestyle="--", alpha=0.8,
                   label=f"Précurseur  m/z = {precursor:.4f}")

        ax.set_xlim(max(0, mz_arr.min() - 25), mz_arr.max() + 30)
        ax.set_ylim(-8, 120)
        ax.set_xlabel("m/z", fontsize=11)
        ax.set_ylabel("Intensité relative (%)", fontsize=11)
        ax.tick_params(labelsize=9)
        ax.legend(fontsize=9, loc="upper right")

        # Grille légère
        ax.yaxis.grid(True, linestyle=":", linewidth=0.5, alpha=0.5)
        ax.set_axisbelow(True)

        # Légende couleurs
        from matplotlib.patches import Patch
        legend_elem = [
            Patch(facecolor="#c0392b", label="Base peak / ≥75%"),
            Patch(facecolor="#e67e22", label="Moyen 25–75%"),
            Patch(facecolor="#3498db", label="Faible <25%"),
        ]
        ax.legend(handles=legend_elem + ax.get_legend_handles_labels()[0],
                  labels=[l.get_label() for l in legend_elem] +
                         ax.get_legend_handles_labels()[1],
                  fontsize=8, loc="upper right")

        name_clean = (sp_data["name"]
                      .replace("[GNPS] ","").replace("[SIRIUS] ","")
                      .replace("[BL] ","").replace("[CLASS] ",""))
        formula  = sp_data.get("formula", "")
        npc      = sp_data.get("npc_class", "")
        formula_str = f"  |  {formula}" if formula not in ["","nan","None"] else ""
        npc_str     = f"  |  {npc}"     if npc     not in ["","nan","None"] else ""

        ax.set_title(
            f"{name_clean}\n"
            f"m/z = {precursor:.4f}  |  RT = {sp_data['rt']:.2f} min"
            f"  |  Scan = {sp_data['scan_id']}"
            f"{formula_str}{npc_str}\n"
            f"{len(peaks)} fragments  |  Intensité max dataset = {sp_data['max_signal']:.0f}",
            fontsize=10, pad=8
        )

        plt.tight_layout()
        plt.show()
        self.log(f"🔬 Spectre affiché : {name_clean} | m/z={precursor:.4f} | {len(peaks)} pics")

        # ✅ Liste précise (4 décimales) des pics principaux, pour identification
        # de formule brute (évite de devoir zoomer/survoler le graphique).
        top_for_log = sorted(top_idx, key=lambda i: int_arr[i], reverse=True)
        self.log("   Pics principaux (masse exacte 4 déc.) :")
        for i in top_for_log:
            loss_exact = precursor - mz_arr[i]
            self.log(f"     • m/z={mz_arr[i]:.4f}  "
                     f"Int={int_arr[i]:.1f}%  "
                     f"perte={loss_exact:.4f} Da")

    # ──────────────────────────────────────────────────────
    # MODE BATCH — Top-N spectres en grille (ancien mode)
    # ──────────────────────────────────────────────────────

    def show_spectrum_for_molecule(self):
        """
        MODE BATCH : affiche les spectres du Top-N en grille (3×N),
        utile pour un aperçu rapide de toutes les molécules d'intérêt.
        """
        if not hasattr(self, "mgf_spectra") or not self.mgf_spectra:
            self.log("⚠️ Chargez d'abord un fichier MGF (bouton '📥 Charger MGF')")
            return
        if self.df is None:
            self.log("⚠️ Chargez d'abord un fichier CX/CSV"); return

        df, cols = self.filtered_df()
        if len(df) == 0:
            self.log("⚠️ Aucune molécule après filtrage"); return

        df = df.copy()
        for c in cols:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
        df["max_signal"] = df[cols].max(axis=1)
        df["mol"]        = df.apply(self.molecule_name, axis=1)

        top_n   = int(self.top_n.get())
        df_show = df.nlargest(top_n, "max_signal")

        found     = 0
        not_found = 0
        spectra_to_plot = []

        for _, row in df_show.iterrows():
            try:    mz = float(row.get("mz", 0))
            except: mz = 0
            try:    rt = float(row.get("rt", 0))
            except: rt = 0

            if mz == 0:
                not_found += 1
                continue

            sp = self._find_spectrum(mz, rt, feature_id=self._get_feature_id(row))
            if sp is None:
                not_found += 1
                continue

            found += 1
            spectra_to_plot.append({
                "name":       str(row["mol"]),
                "mz":         mz,
                "rt":         rt,
                "peaks":      sp.get("peaks", []),
                "scan_id":    sp.get("scan_id", "?"),
                "max_signal": float(row["max_signal"]),
                "formula":    str(row.get("Sirius_molecularFormula",
                                  row.get("molecular_formula", ""))),
                "npc_class":  str(row.get("NPC#class", "")),
            })

        self.log(f"\n🔬 Spectres batch — trouvés : {found} / {found + not_found}")
        if not spectra_to_plot:
            self.log("⚠️ Aucun spectre trouvé — vérifiez la tolérance ppm/RT"); return

        batch = 12
        for batch_start in range(0, len(spectra_to_plot), batch):
            subset = spectra_to_plot[batch_start:batch_start + batch]
            n      = len(subset)
            ncols  = min(3, n)
            nrows  = (n + ncols - 1) // ncols

            fig, axes = plt.subplots(
                nrows, ncols,
                figsize=(ncols * 5.5, nrows * 3.8),
                squeeze=False
            )
            fig.suptitle(
                f"Spectres MS/MS — Top {top_n} (grille {batch_start // batch + 1})",
                fontsize=12, fontweight="bold"
            )

            for idx, sp_data in enumerate(subset):
                ax    = axes[idx // ncols][idx % ncols]
                peaks = sp_data["peaks"]

                if not peaks:
                    ax.text(0.5, 0.5, "Pas de pics",
                            ha="center", va="center", transform=ax.transAxes)
                    ax.set_title(sp_data["name"][:35], fontsize=7)
                    continue

                mz_arr  = np.array([p[0] for p in peaks])
                int_arr = np.array([p[1] for p in peaks])
                if int_arr.max() > 0:
                    int_arr = int_arr / int_arr.max() * 100.0

                colors = ["#c0392b" if i >= 75 else
                          "#e67e22" if i >= 25 else
                          "#3498db" for i in int_arr]

                ax.vlines(mz_arr, 0, int_arr, colors=colors, linewidth=1.0)
                ax.axhline(0, color="black", linewidth=0.5)

                top5_idx = np.argsort(int_arr)[-5:][::-1]
                for i in top5_idx:
                    ax.annotate(
                        f"{mz_arr[i]:.2f}",
                        xy=(mz_arr[i], int_arr[i]),
                        xytext=(0, 4), textcoords="offset points",
                        fontsize=6.5, ha="center", color="#2c3e50"
                    )

                ax.axvline(sp_data["mz"], color="green",
                           linewidth=1.0, linestyle="--", alpha=0.7)
                ax.set_xlim(max(0, mz_arr.min() - 20), mz_arr.max() + 20)
                ax.set_ylim(-5, 115)
                ax.set_xlabel("m/z", fontsize=8)
                ax.set_ylabel("Int. rel. (%)", fontsize=8)
                ax.tick_params(labelsize=7)

                name_s = (sp_data["name"][:32]
                          .replace("[GNPS] ","").replace("[SIRIUS] ",""))
                title  = (f"{name_s}\n"
                          f"m/z={sp_data['mz']:.4f} | RT={sp_data['rt']:.2f} | "
                          f"{len(peaks)} pics")
                ax.set_title(title, fontsize=7, pad=3)

            for idx in range(len(subset), nrows * ncols):
                axes[idx // ncols][idx % ncols].set_visible(False)

            plt.tight_layout()
            plt.show()

        self.log(f"✅ {found} spectre(s) affiché(s) en grille")

    def export_spectra_mgf(self):
        """
        Exporte les spectres MS/MS des molécules intéressantes
        (top_n après filtrage) dans un nouveau fichier MGF.
        Utile pour re-soumettre à GNPS ou SIRIUS en ciblé.
        """
        if not hasattr(self, "mgf_spectra") or not self.mgf_spectra:
            self.log("⚠️ Chargez d'abord un fichier MGF"); return
        if self.df is None:
            self.log("⚠️ Chargez d'abord un fichier CX/CSV"); return

        df, cols = self.filtered_df()
        if len(df) == 0:
            self.log("⚠️ Aucune molécule après filtrage"); return

        df = df.copy()
        for c in cols:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
        df["max_signal"] = df[cols].max(axis=1)
        df["mol"]        = df.apply(self.molecule_name, axis=1)

        top_n    = int(self.top_n.get())
        df_show  = df.nlargest(top_n, "max_signal")

        lines   = []
        n_found = 0

        for _, row in df_show.iterrows():
            try:    mz = float(row.get("mz", 0))
            except: mz = 0
            try:    rt = float(row.get("rt", 0))
            except: rt = 0
            mol_name = str(row["mol"]).replace("[GNPS] ","").replace("[SIRIUS] ","")

            if mz == 0:
                continue

            sp = self._find_spectrum(mz, rt, feature_id=self._get_feature_id(row))
            if sp is None:
                continue

            peaks = sp.get("peaks", [])
            if not peaks:
                continue

            n_found += 1
            lines.append("BEGIN IONS")
            lines.append(f"FEATURE_ID={n_found}")
            lines.append(f"PEPMASS={mz:.6f}")
            lines.append(f"RTINSECONDS={rt * 60:.2f}")
            lines.append(f"NAME={mol_name}")
            lines.append(f"SCAN_ID={sp.get('scan_id', n_found)}")
            lines.append(f"CHARGE={sp.get('charge', '1+')}")
            # Normaliser → intensité absolue conservée
            for m, i in sorted(peaks, key=lambda x: x[0]):
                lines.append(f"{m:.5f}\t{i:.1f}")
            lines.append("END IONS")
            lines.append("")

        if not lines:
            self.log("⚠️ Aucun spectre à exporter"); return

        path = filedialog.asksaveasfilename(
            defaultextension=".mgf",
            filetypes=[("MGF", "*.mgf"), ("Tous", "*.*")],
            title="Exporter spectres MS/MS sélectionnés"
        )
        if not path:
            return

        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        self.log(f"✅ Export MGF : {n_found} spectres → {path}")
        self.log("   → Prêt pour re-soumission GNPS / SIRIUS ciblé")


# =====================================================
# MAIN
# =====================================================

if __name__ == "__main__":
    import traceback, sys, argparse, os

    parser = argparse.ArgumentParser(
        description="LC-MS OSMAC — screening batch des molécules connues depuis un réseau CX")
    parser.add_argument("cx_file", nargs="?", default="souches.cx",
                        help="Fichier CX/CX2/CSV (défaut : souches.cx)")
    parser.add_argument("--no-auto-analysis", action="store_true",
                        help="Ne pas lancer automatiquement batch + heatmap + ACP")
    args = parser.parse_args()

    print("🔍 Vérification des dépendances...")
    missing = []
    for lib, pkg in [
        ("numpy", "numpy"), ("pandas", "pandas"), ("seaborn", "seaborn"),
        ("matplotlib", "matplotlib"), ("sklearn", "scikit-learn"),
        ("customtkinter", "customtkinter"), ("openpyxl", "openpyxl"),
    ]:
        try:
            __import__(lib)
            print(f"  ✅ {lib}")
        except ImportError:
            print(f"  ❌ {lib} MANQUANT → pip install {pkg}")
            missing.append(pkg)
    if missing:
        print("\n❌ Installez les modules manquants :")
        print(f"   pip install {' '.join(missing)}")
        input("\nAppuyez sur Entrée pour quitter...")
        sys.exit(1)

    try:
        app = LCMSApp()
        requested_cx = args.cx_file
        if not os.path.isabs(requested_cx) and not os.path.isfile(requested_cx):
            script_dir_candidate = os.path.join(os.path.dirname(os.path.abspath(__file__)), requested_cx)
            if os.path.isfile(script_dir_candidate):
                requested_cx = script_dir_candidate
        app.startup_cx_path = os.path.abspath(requested_cx)
        def startup_load_and_analyze():
            cx_path = app.startup_cx_path
            if not os.path.isfile(cx_path):
                from tkinter import messagebox
                messagebox.showerror("Fichier CX introuvable",
                    f"Le fichier indiqué n'existe pas :\n{cx_path}\n\nPlacez souches.cx dans le dossier du script ou donnez son chemin en paramètre.", parent=app)
                return
            app.load_file(cx_path)
            if app.df is None or app.df.empty:
                return
            app.log("\n⚙️ Paramètres initiaux : souche=" + app.selected_strain.get() +
                    " | intensité minimale=1000 | recherche de toutes les molécules connues")
            if not args.no_auto_analysis:
                app.batch_search_known_molecules()
                if app.known_df is not None and not app.known_df.empty:
                    app.after(300, app.heatmap_known)
                    app.after(900, app.pca_known)
        app.after(500, startup_load_and_analyze)
        app.mainloop()
    except Exception:
        print("\n❌ ERREUR AU DÉMARRAGE :")
        traceback.print_exc()
        input("\nAppuyez sur Entrée pour quitter...")
