"""Pre-specified candidate fibrosis, stromal, trial-target, and specificity-control gene panel.

Locked BEFORE extracting Kong Visium, E-MTAB-11792, or Oxford GSE284230/GSE283945 expression matrices
to prevent post-hoc gene cherry-picking. Every gene belongs to an explicit functional category.
"""

GENE_GROUPS = {
    # 1. Exact 8 seed genes from Codex's Wave 6 Kong scRNA pilot (all preserved verbatim)
    "pilot_core": [
        "CTHRC1", "GLIS3", "TWIST1", "POSTN", "IL11", "FAP", "COL1A1", "PDGFRA",
    ],
    # 2. Pre-specified canonical ECM / myofibroblast / activated-fibroblast markers
    "ecm_fibroblast": [
        "COL1A2", "COL3A1", "COL4A1", "COL5A1", "COL5A2", "COL6A1", "COL6A2", "COL6A3",
        "FN1", "SPARC", "LUM", "DCN", "COMP", "THBS1", "THBS2", "TNC", "ASPN", "MFAP5",
        "LOX", "LOXL1", "LOXL2", "TIMP1", "TIMP2", "SERPINE1", "LRRC15", "PDGFRB",
        "SFRP2", "SFRP4", "WNT5A", "GREM1", "GREM2", "INHBA", "TGFB1", "TGFB3", "TGFBI",
        "SMAD3", "CCN2", "VIM", "PRRX1", "RUNX2", "SNAI1", "SNAI2", "ZEB1", "ZEB2",
        "IL24", "CHI3L1", "TNXB", "COL15A1", "PI16", "MFAP4", "ELN", "FBLN1", "MGP",
        "BGN", "VCAN", "CXCL12", "CXCL14", "CLU", "IGFBP5", "IGFBP7", "ADAM12", "MXRA5",
        "AEBP1", "PALLD", "FLNA", "SOX9", "KLF4", "ZNF281",
    ],
    # 3. IBDVerse fibroblast-state anchors & GLIS3 / mechanosensing pathway genes
    "ibdverse_and_mechano": [
        "CPM", "ADAMDEC1", "ADGRL3", "YAP1", "WWTR1", "PIEZO1", "PIEZO2",
        "ITGB1", "ITGA5", "ITGAV", "ITGB6", "ITGB8", "PTK2", "HDAC1", "HDAC2", "HDAC6",
        "SHH", "GLI1", "GLI2", "HHIP", "WNT2", "WNT2B", "RSPO3", "NRG1", "BMP4", "BMP5",
    ],
    # 4. Targets of the 11 stricturing CD trials (from 421-trial ledger) + major emerging targets
    "clinical_trial_targets": [
        "TGFBR1", "TGFBR2", "ROCK1", "ROCK2", "IL1RL2", "IL36G", "IL36A", "IL36B",
        "PPARG", "IL23A", "IL12B", "IL12RB1", "TNF", "TNFRSF1A", "TNFSF15", "TNFRSF25",
        "OSMR", "OSM", "IL13RA2", "IL13", "IL4R", "DPP4", "IL1RL1", "IL33", "TSLP",
        "MMP13", "AXL", "MERTK", "PDGFA", "PDGFB", "FGFR1", "FGFR2", "CSF1", "CCL2",
        "ACKR3", "GPR68", "NOX4", "STAT3", "JAK1", "TYK2",
    ],
    # 5. Smooth-muscle / muscularis propria hyperplasia markers (key layer/stricture confounder!)
    "smooth_muscle": [
        "ACTA2", "MYH11", "DES", "CNN1", "ACTG2", "TAGLN", "MYLK", "MYOCD", "LMOD1",
        "SMTN", "CALD1", "SYNM", "SORBS1",
    ],
    # 6. Acute mucosal ulceration / neutrophil / inflammatory wound-repair controls
    "ulcer_inflammation": [
        "S100A8", "S100A9", "S100A12", "CXCL8", "CXCL1", "CXCL2", "CXCL3", "CXCL5",
        "CXCL9", "CXCL10", "CXCL11", "FCGR3B", "CSF3R", "LCN2", "DUOX2", "PTGS2",
        "IL1B", "IL1A", "IL6", "TREM1", "MMP1", "MMP3", "MMP9", "MMP10", "MMP12",
        "PLAU", "PLAUR", "ICAM1", "VCAM1", "SELE", "NOS2", "PROK2", "IL1RN",
        "TNFAIP6", "SOD2", "OLR1", "CCL20", "CCL3", "CCL4", "IFNG", "IL17A",
    ],
    # 7. Myeloid / macrophage markers (potential active mediators — ALWAYS show unadj + adj!)
    "myeloid_macrophage": [
        "CD68", "CD14", "CD163", "FCGR3A", "CSF1R", "SPP1", "C1QA", "C1QB", "C1QC",
        "MS4A7", "APOE", "LILRB2", "MARCO", "MRC1", "CD86", "ITGAM", "CD80", "LYZ",
        "AIF1", "TYROBP", "FCER1G", "HMOX1", "F13A1", "FOLR2", "TREM2", "LGALS3",
    ],
    # 8. Lymphocyte / immune pan-markers + endothelial + epithelial erosion controls
    "lymphocyte_endo_epi": [
        "PTPRC", "CD3D", "CD3E", "CD4", "CD8A", "FOXP3", "IL7R", "NKG7", "GZMB",
        "CD19", "MS4A1", "MZB1", "SDC1", "IGHA1", "IGHG1", "IGKC", "JCHAIN",
        "PECAM1", "VWF", "CDH5", "ACKR1", "PLVAP", "PROX1", "LYVE1", "RGS5", "MCAM",
        "EPCAM", "CDH1", "KRT8", "KRT18", "KRT19", "KRT20", "VIL1", "OLFM4", "LGR5",
        "MUC2", "TFF3", "FABP1", "FABP2", "APOA1", "APOA4", "DEFA5", "DEFA6", "REG1A",
        "REG1B", "REG3A", "LCN1", "MUC5AC", "MUC6", "S100P", "CLDN4",
    ],
    # 9. Adipose / creeping fat & cell cycle controls
    "adipose_cycle": [
        "ADIPOQ", "LEP", "PLIN1", "FABP4", "PPARG", "LPL", "CD36", "MKI67", "TOP2A",
        "CDK1", "RRM2", "TK1", "PCNA", "KIF20A",
    ],
    # 10. Enteric glia / neuron / housekeeping
    "glia_hk": [
        "S100B", "SOX10", "PLP1", "ELAVL4", "TUBB3", "GAPDH", "ACTB", "B2M", "RPLP0", "EEF1A1",
    ],
}

def all_panel_genes():
    seen = set()
    out = []
    for k, gs in GENE_GROUPS.items():
        for g in gs:
            if g not in seen:
                seen.add(g)
                out.append(g)
    return out

def gene_to_group():
    m = {}
    for k, gs in GENE_GROUPS.items():
        for g in gs:
            m.setdefault(g, k)
    return m

if __name__ == "__main__":
    gs = all_panel_genes()
    print(f"Total unique pre-specified panel genes: {len(gs)}")
    for k, v in GENE_GROUPS.items():
        print(f"  {k}: {len(v)}")
