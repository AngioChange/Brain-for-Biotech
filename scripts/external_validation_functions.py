"""
External single-cell validation of the BfBio ranking. It is used by notebooks/External validation.ipynb.

Based on the manuscript, this script aims at answering the followinf question: in endothelial cells of donors that were NOT used to derive the training genes, are thegenes ranked high by BfBio expressed specifically in stalk-like cells, compared with tip cells, with the other endothelial cells and with proliferating cells?

Design in short
    1. Every cell of the external atlas gets three scores: stalk-like (from the training genes), tip (from
       literature markers) and cell cycle (S and G2/M genes of Tirosh et al. 2016).
    2. Cells are assigned to one of four states: proliferating, stalk_like, tip, other.
    3. Counts are summed per donor and per state (pseudobulk), so that the donor is the unit of replication.
       Genes with too few counts are left out, by the rule of edgeR's filterByExpr.
    4. Each gene is tested with a paired comparison within donors: stalk_like vs tip, stalk_like vs other,
       tip vs other, proliferating vs non-proliferating, with and without adjustment for the cell-cycle score.
    5. The BfBio ranking is then evaluated against these external labels, next to the degree baseline and
       against random gene sets matched on weighted degree and on expression level. The genes that define a
       state (the training genes and the tip markers) are left out of this evaluation.


"""

import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats

VERSION = 6


# Generating the genes lists

# Cell-cycle genes of Tirosh et al. (Science 2016), as distributed with Seurat (cc.genes). Previous symbols
# are listed next to the current ones (MLF1IP/CENPU, FAM64A/PIMREG, HN1/JPT1): only those found in the atlas are used.
S_GENES = ["MCM5", "PCNA", "TYMS", "FEN1", "MCM2", "MCM4", "RRM1", "UNG", "GINS2", "MCM6", "CDCA7", "DTL", "PRIM1",
           "UHRF1", "MLF1IP", "CENPU", "HELLS", "RFC2", "RPA2", "NASP", "RAD51AP1", "GMNN", "WDR76", "SLBP", "CCNE2",
           "UBR7", "POLD3", "MSH2", "ATAD2", "RAD51", "RRM2", "CDC45", "CDC6", "EXO1", "TIPIN", "DSCC1", "BLM",
           "CASP8AP2", "USP1", "CLSPN", "POLA1", "CHAF1B", "BRIP1", "E2F8"]

G2M_GENES = ["HMGB2", "CDK1", "NUSAP1", "UBE2C", "BIRC5", "TPX2", "TOP2A", "NDC80", "CKS2", "NUF2", "CKS1B", "MKI67",
             "TMPO", "CENPF", "TACC3", "FAM64A", "PIMREG", "SMC4", "CCNB2", "CKAP2L", "CKAP2", "AURKB", "BUB1",
             "KIF11", "ANP32E", "TUBB4B", "GTSE1", "KIF20B", "HJURP", "CDCA3", "HN1", "JPT1", "CDC20", "TTK", "CDC25C",
             "KIF2C", "RANGAP1", "NCAPD2", "DLGAP5", "CDCA2", "CDCA8", "ECT2", "KIF23", "HMMR", "AURKA", "PSRC1",
             "ANLN", "LBR", "CKAP5", "CENPE", "CTCF", "NEK2", "G2E3", "GAS2L3", "CBX5", "CENPA"]

# Tip-cell markers commonly used in the literature. Edit this list in the notebook if you prefer another one;
# training genes are removed from it automatically. These markers define the tip state, so they are higher in tip
# cells by construction: like the training genes, they are left out of the evaluation of the ranking (version 6).
TIP_GENES = ["ESM1", "ANGPT2", "APLN", "DLL4", "PDGFB", "KCNE3", "CXCR4", "ADM", "PGF", "KDR", "UNC5B", "FLT4"]

# Reading the BfBio outputs

def read_gene_list(path):
    rows = []
    with open(path) as file:
        for line in file:
            fields = [field.strip().strip('"').strip("'") for field in line.replace(";", ",").replace("\t", ",").split(",")]
            if any(field != "" for field in fields):
                rows.append(fields)
    n_columns = max(len(fields) for fields in rows)
    genes = []
    for column in range(n_columns):
        values = [fields[column] for fields in rows if len(fields) > column and fields[column] != ""]
        if not all(value.replace(".", "", 1).isdigit() for value in values[1:]):
            genes = values
            break
    if len(genes) > 0 and genes[0].lower() in ["gene", "genes", "symbol", "symbols", "name", "names", "x", "0"]:
        genes = genes[1:]
    return list(dict.fromkeys(genes))


def read_ranking(path, gene_col = None, score_col = None, degree_col = None):
    table = pd.read_csv(path)
    lower = {column: str(column).lower() for column in table.columns}

    if gene_col is None:
        named = [c for c in table.columns if lower[c] in ["gene", "genes", "symbol", "node", "name"]]
        text = [c for c in table.columns if not pd.api.types.is_numeric_dtype(table[c])]
        if len(named) + len(text) == 0:
            raise ValueError(f"No gene column found in {path}: give gene_col.")
        gene_col = named[0] if len(named) > 0 else text[0]
    if score_col is None:
        exact = [c for c in table.columns if lower[c] in ["score", "ppr_score", "pagerank", "ppr", "pagerank_score"]]
        partial = [c for c in table.columns if "score" in lower[c] and "log" not in lower[c]]
        if len(exact) + len(partial) == 0:
            raise ValueError(f"No score column found in {path}: give score_col.")
        score_col = exact[0] if len(exact) > 0 else partial[0]
    if degree_col is None:
        weighted = [c for c in table.columns if "degree" in lower[c] and "weight" in lower[c]]
        any_degree = [c for c in table.columns if "degree" in lower[c]]
        degree_col = weighted[0] if len(weighted) > 0 else (any_degree[0] if len(any_degree) > 0 else None)
    print(f"Ranking read from {path}")
    print(f"  gene column: {gene_col} | score column: {score_col} | weighted degree column: {degree_col}")

    table = table.rename(columns = {gene_col: "gene", score_col: "score"})
    if degree_col is not None:
        table = table.rename(columns = {degree_col: "weighted_degree"})
    table["gene"] = table["gene"].astype(str)
    if table["gene"].duplicated().any():
        raise ValueError("The ranking contains duplicated gene symbols.")
    table = table.sort_values("score", ascending = False).reset_index(drop = True)
    table["rank"] = np.arange(1, len(table) + 1)
    print(f"  {len(table)} genes")
    return table


# Reading the external atlas

def _looks_like_counts(matrix, n = 5000, seed = 0):
    values = matrix.data if sp.issparse(matrix) else np.asarray(matrix).ravel()
    values = values[values != 0]
    if len(values) == 0:
        return False
    rng = np.random.default_rng(seed)
    sample = values[rng.integers(0, len(values), size = min(n, len(values)))]
    return bool(np.all(np.abs(sample - np.round(sample)) < 1e-6))


def _resolve_h5ad(path):
    import gzip
    import os
    import shutil

    path = str(path)
    with open(path, "rb") as file:
        head = file.read(8)
    if head == b"\x89HDF\r\n\x1a\n":
        if path.endswith(".gz"):
            print(f"{os.path.basename(path)} is already an HDF5 file despite its .gz name: it is read as it is.")
        return path
    if head[:2] == b"\x1f\x8b":
        target = path[:-3] if path.endswith(".gz") else path + ".h5ad"
        if not os.path.exists(target):
            print(f"Decompressing {path} (done once; this can take a few minutes)")
            with gzip.open(path, "rb") as source, open(target + ".part", "wb") as destination:
                shutil.copyfileobj(source, destination, length = 16 * 1024 * 1024)
            os.replace(target + ".part", target)
        return _resolve_h5ad(target)
    raise ValueError(f"{path} is neither an HDF5 (.h5ad) file nor a gzip archive (first bytes: {head!r}). "
                     "The download is probably incomplete or is not the expression file: download it again.")


def _add_metadata(obs, meta_file):
    meta = pd.read_csv(meta_file, low_memory = False)
    cells = set(obs.index)
    overlap = {column: meta[column].astype(str).isin(cells).mean() for column in meta.columns
               if not pd.api.types.is_float_dtype(meta[column])}
    key = max(overlap, key = overlap.get) if len(overlap) > 0 else None
    if key is None or overlap[key] == 0:
        raise ValueError(f"No column of {meta_file} contains the cell identifiers of the expression file.\n"
                         f"  Expression file, first cells: {list(obs.index[:3])}\n"
                         f"  Metadata table, first row: {meta.iloc[0].to_dict()}")
    meta = meta.drop_duplicates(subset = key)
    meta.index = meta[key].astype(str).values
    new_columns = [column for column in meta.columns if column not in obs.columns and column != key]
    matched = obs.index.isin(meta.index)
    print(f"Metadata from {meta_file}: cells matched on column '{key}', {int(matched.sum())} of {len(obs)} cells found, "
          f"{len(new_columns)} columns added")
    if matched.mean() < 0.9:
        warnings.warn(f"Only {matched.mean():.0%} of the cells have a row in the metadata table.")
    return obs.join(meta[new_columns], how = "left")


def load_atlas(path, symbol_fixes = None, meta_file = None):
    path = _resolve_h5ad(path)
    import anndata

    adata = anndata.read_h5ad(path)
    candidates = []
    if "counts" in adata.layers:
        candidates.append(("layers['counts']", adata.layers["counts"], np.asarray(adata.var_names)))
    if adata.raw is not None:
        candidates.append(("raw.X", adata.raw.X, np.asarray(adata.raw.var_names)))
    candidates.append(("X", adata.X, np.asarray(adata.var_names)))

    chosen = None
    for name, matrix, genes in candidates:
        if _looks_like_counts(matrix):
            chosen = (name, matrix, genes, "counts")
            break
    if chosen is None:
        for name, matrix, genes in candidates:
            values = matrix.data if sp.issparse(matrix) else np.asarray(matrix).ravel()
            if len(values) > 0 and values.min() >= 0 and values.max() < 20:
                base = None
                if isinstance(adata.uns.get("log1p", None), dict):
                    base = adata.uns["log1p"].get("base", None)
                matrix = sp.csr_matrix(matrix, dtype = np.float64, copy = True)
                matrix.data = np.expm1(matrix.data * (np.log(base) if base is not None else 1.0))
                chosen = (name, matrix, genes, "normalised")
                break
    if chosen is None:
        raise ValueError("Neither raw counts nor log-normalised values were found in this file (the values look "
                         "scaled). Ask for, or download, the version of the atlas with raw counts.")
    name, matrix, genes, kind = chosen
    print(f"Expression values taken from {name}: {kind}")
    if kind == "normalised":
        print("  WARNING: no raw counts in the file. Log-normalised values were converted back and are used as counts.")

    counts = sp.csr_matrix(matrix, dtype = np.float32)
    genes = np.array([str(gene) for gene in genes])
    if symbol_fixes:
        genes = np.array([symbol_fixes.get(gene, gene) for gene in genes])
    keep = ~pd.Series(genes).duplicated().values
    if (~keep).sum() > 0:
        warnings.warn(f"{(~keep).sum()} duplicated gene symbols in the atlas: the first occurrence is kept.")
        counts, genes = counts[:, np.where(keep)[0]], genes[keep]
    obs = adata.obs.copy()
    obs.index = obs.index.astype(str)
    print(f"  {counts.shape[0]} cells, {counts.shape[1]} genes")
    if meta_file is not None:
        obs = _add_metadata(obs, meta_file)
    return {"counts": counts, "genes": genes, "obs": obs, "kind": kind}


def describe_atlas(atlas, max_levels = 12):
    obs = atlas["obs"]
    for column in obs.columns:
        n = obs[column].nunique()
        if not pd.api.types.is_numeric_dtype(obs[column]) or pd.api.types.is_bool_dtype(obs[column]) or n <= max_levels:
            levels = [str(level) for level in obs[column].astype(str).value_counts().index[:max_levels]]
            print(f"{column}: {n} values, e.g. {levels}")
        else:
            print(f"{column}: numeric, {float(obs[column].min()):.3g} to {float(obs[column].max()):.3g}")


def subset_atlas(atlas, keep):
    if isinstance(keep, str):
        try:
            keep = atlas["obs"].eval(keep).values
        except Exception as error:
            raise ValueError(f"The cell filter could not be applied: {error}\n  Filter: {keep}\n"
                             f"  Columns of the cell table: {list(atlas['obs'].columns)}\n"
                             "  Use these column names (between backticks when they contain a dot or a space).") from None
    keep = np.asarray(keep, dtype = bool)
    print(f"Cells kept: {keep.sum()} of {len(keep)}")
    return {"counts": atlas["counts"][np.where(keep)[0]], "genes": atlas["genes"],
            "obs": atlas["obs"].loc[keep].copy(), "kind": atlas["kind"]}


def coverage_report(atlas, ranking, training_genes, candidates):
    in_atlas = set(atlas["genes"])
    rows = []
    for name, genes in [("ranking", list(ranking["gene"])), ("training genes", list(training_genes)),
                        ("candidates", list(candidates))]:
        found = [gene for gene in genes if gene in in_atlas]
        rows.append({"gene_set": name, "n": len(genes), "in_atlas": len(found),
                     "share": round(len(found) / max(len(genes), 1), 3)})
    missing_training = [gene for gene in training_genes if gene not in in_atlas]
    missing_candidates = [gene for gene in candidates if gene not in in_atlas]
    print(f"Training genes absent from the atlas ({len(missing_training)}): {missing_training}")
    print(f"Candidates absent from the atlas ({len(missing_candidates)}): {missing_candidates[:30]}"
          + (" ..." if len(missing_candidates) > 30 else ""))
    print("If a gene is only named differently, add the pair to symbol_fixes and reload the atlas.")
    return pd.DataFrame(rows)


# Cell scores and cell states

def expression_summary(atlas):
    counts = atlas["counts"]
    totals = np.asarray(counts.sum(axis = 1)).ravel().astype(np.float64)
    totals[totals == 0] = 1.0
    gene_means = np.asarray(counts.T @ (1e4 / totals)).ravel() / counts.shape[0]
    return totals, gene_means


def module_score(atlas, gene_set, totals = None, gene_means = None, n_bins = 25, ctrl_size = 50, seed = 0):
    counts, genes = atlas["counts"], atlas["genes"]
    if totals is None or gene_means is None:
        totals, gene_means = expression_summary(atlas)
    position = pd.Series(np.arange(len(genes)), index = genes)
    used = [gene for gene in dict.fromkeys(gene_set) if gene in position.index]
    if len(used) < 3:
        raise ValueError(f"Only {len(used)} genes of the set are in the atlas: a score needs at least 3.")
    set_idx = position.loc[used].values

    rng = np.random.default_rng(seed)
    bins = pd.qcut(pd.Series(gene_means).rank(method = "first"), n_bins, labels = False).values
    in_set = np.zeros(len(genes), dtype = bool)
    in_set[set_idx] = True
    ctrl_idx, ctrl_weight = [], []
    for b in np.unique(bins[set_idx]):
        pool = np.where((bins == b) & (~in_set))[0]
        drawn = rng.choice(pool, size = min(ctrl_size, len(pool)), replace = False)
        ctrl_idx.append(drawn)
        # weight of this bin = number of genes of the set that fall in it
        ctrl_weight.append(np.full(len(drawn), (bins[set_idx] == b).sum() / len(drawn)))
    ctrl_idx, ctrl_weight = np.concatenate(ctrl_idx), np.concatenate(ctrl_weight)

    def mean_lognorm(idx, weights = None):
        sub = sp.csr_matrix(counts[:, idx], dtype = np.float64)
        sub = sp.diags(1e4 / totals) @ sub
        sub.data = np.log1p(sub.data)
        if weights is None:
            return np.asarray(sub.mean(axis = 1)).ravel()
        return np.asarray(sub @ weights).ravel() / weights.sum()

    return mean_lognorm(set_idx) - mean_lognorm(ctrl_idx, ctrl_weight), used


def robust_z(values):
    values = np.asarray(values, dtype = np.float64)
    median = np.median(values)
    mad = 1.4826 * np.median(np.abs(values - median))
    return (values - median) / (mad if mad > 0 else (values.std() if values.std() > 0 else 1.0))


def _z_within(values, batch = None, min_batch = 200):
    values = np.asarray(values, dtype = np.float64)
    if batch is None:
        return robust_z(values)
    batch = pd.Series(np.asarray(batch).astype(str))
    sizes = batch.map(batch.value_counts())
    batch = batch.where(sizes >= min_batch, "small batches pooled").values
    z = np.zeros(len(values))
    for b in np.unique(batch):
        z[batch == b] = robust_z(values[batch == b])
    return z


def assign_states(stalk_score, tip_score, cycle_score, stalk_fraction = 0.15, tip_fraction = 0.15, cycle_z = 3.0,
                  batch = None):
    proliferating = _z_within(cycle_score, batch) > cycle_z
    quiet = ~proliferating
    z_stalk, z_tip = np.zeros(len(proliferating)), np.zeros(len(proliferating))
    quiet_batch = None if batch is None else np.asarray(batch)[quiet]
    z_stalk[quiet] = _z_within(np.asarray(stalk_score)[quiet], quiet_batch)
    z_tip[quiet] = _z_within(np.asarray(tip_score)[quiet], quiet_batch)
    stalk_cut = np.quantile(z_stalk[quiet], 1 - stalk_fraction)
    tip_cut = np.quantile(z_tip[quiet], 1 - tip_fraction)
    states = np.full(len(proliferating), "other", dtype = object)
    states[quiet & (z_stalk >= stalk_cut) & (z_stalk > z_tip)] = "stalk_like"
    states[quiet & (z_tip >= tip_cut) & (z_tip >= z_stalk)] = "tip"
    states[proliferating] = "proliferating"
    return states


def states_from_labels(labels, state_map):
    labels = pd.Series(labels).astype(str).values
    states = np.full(len(labels), "other", dtype = object)
    for state in ["stalk_like", "tip", "proliferating"]:
        states[np.isin(labels, list(state_map.get(state, [])))] = state
    return states


# Pseudobulk and paired tests

def pseudobulk(atlas, donors, groups, cycle_score, min_cells = 20):
    donors, groups = np.asarray(donors).astype(str), np.asarray(groups).astype(str)
    keys = pd.Series(donors) + "|" + pd.Series(groups)
    codes, uniques = pd.factorize(keys)
    n_cells = np.bincount(codes, minlength = len(uniques))
    indicator = sp.csr_matrix((np.ones(len(codes), dtype = np.float32), (codes, np.arange(len(codes)))),
                              shape = (len(uniques), len(codes)))
    sums = np.asarray((indicator @ atlas["counts"]).todense(), dtype = np.float64)
    cycle = np.bincount(codes, weights = np.asarray(cycle_score, dtype = np.float64), minlength = len(uniques)) / n_cells
    info = pd.DataFrame({"sample": uniques, "donor": [key.rsplit("|", 1)[0] for key in uniques],
                         "group": [key.rsplit("|", 1)[1] for key in uniques], "n_cells": n_cells,
                         "library_size": sums.sum(axis = 1), "cycle": cycle})
    keep = (info["n_cells"] >= min_cells).values
    info = info.loc[keep].reset_index(drop = True)
    sums = pd.DataFrame(sums[keep], index = info["sample"].values, columns = atlas["genes"])
    return sums, info


def log_cpm(sums, prior_count = 2.0):
    values = sums.values
    library = values.sum(axis = 1)
    library[library == 0] = 1.0
    prior = prior_count * library / library.mean()
    logcpm = np.log2((values + prior[:, None]) / (library + 2 * prior)[:, None] * 1e6)
    return pd.DataFrame(logcpm, index = sums.index, columns = sums.columns)


def expressed_genes(sums, info, min_count = 10, min_total_count = 15):
    values = sums.values
    library = values.sum(axis = 1)
    cpm = values / np.where(library > 0, library, 1.0)[:, None] * 1e6
    cutoff = min_count / np.median(library) * 1e6
    smallest = info["group"].value_counts().min()
    needed = smallest if smallest <= 10 else 10 + (smallest - 10) * 0.7
    return ((cpm >= cutoff).sum(axis = 0) >= needed - 1e-9) & (values.sum(axis = 0) >= min_total_count)


def bh_adjust(pvalues):
    pvalues = np.asarray(pvalues, dtype = np.float64)
    adjusted = np.full(len(pvalues), np.nan)
    ok = np.where(~np.isnan(pvalues))[0]
    if len(ok) == 0:
        return adjusted
    order = ok[np.argsort(pvalues[ok])]
    ranked = pvalues[order] * len(ok) / np.arange(1, len(ok) + 1)
    adjusted[order] = np.minimum(np.minimum.accumulate(ranked[::-1])[::-1], 1.0)
    return adjusted


def paired_contrast(logcpm, info, group_a, group_b, measured):
    a = info[info["group"] == group_a].set_index("donor")
    b = info[info["group"] == group_b].set_index("donor")
    donors = sorted(set(a.index) & set(b.index))
    n = len(donors)
    if n < 6:
        raise ValueError(f"Only {n} donors have both '{group_a}' and '{group_b}' pseudobulk samples; at least 6 are "
                         "needed. Lower min_cells, raise the state fractions, or use a larger atlas.")
    genes = logcpm.columns[measured]
    D = logcpm.loc[a.loc[donors, "sample"].values, genes].values - logcpm.loc[b.loc[donors, "sample"].values, genes].values
    # Composition correction: when one state switches on a large programme, every other gene looks slightly lower
    # in counts per million. Each donor's differences are therefore centred on their median over reference genes:
    # the upper half of the measured genes by expression (least noisy) whose average difference over the donors
    # lies between the first and third quartiles (the genes that do not differ between the two states). This is
    # the idea of edgeR's TMM normalisation, applied to each pair of samples.
    expression = (logcpm.loc[a.loc[donors, "sample"].values, genes].values.mean(axis = 0)
                  + logcpm.loc[b.loc[donors, "sample"].values, genes].values.mean(axis = 0)) / 2
    high = expression >= np.median(expression)
    average = D.mean(axis = 0)
    low_q, high_q = np.quantile(average[high], [0.25, 0.75])
    reference = high & (average >= low_q) & (average <= high_q)
    D = D - np.median(D[:, reference], axis = 1, keepdims = True)

    with np.errstate(divide = "ignore", invalid = "ignore"):
        mean = D.mean(axis = 0)
        se = D.std(axis = 0, ddof = 1) / np.sqrt(n)
        t = np.where(se > 0, mean / se, 0.0)
        p = 2 * stats.t.sf(np.abs(t), n - 1)

        x = a.loc[donors, "cycle"].values - b.loc[donors, "cycle"].values
        X = np.column_stack([np.ones(n), x])
        XtX_inv = np.linalg.pinv(X.T @ X)
        beta = XtX_inv @ X.T @ D
        residual = D - X @ beta
        s2 = (residual ** 2).sum(axis = 0) / (n - 2)
        se_adj = np.sqrt(s2 * XtX_inv[0, 0])
        t_adj = np.where(se_adj > 0, beta[0] / se_adj, 0.0)
        p_adj = 2 * stats.t.sf(np.abs(t_adj), n - 2)

    out = pd.DataFrame(np.nan, index = logcpm.columns,
                       columns = ["lfc", "t", "p", "q", "lfc_adj", "t_adj", "p_adj", "q_adj", "share_positive"])
    out.loc[genes, "lfc"], out.loc[genes, "t"], out.loc[genes, "p"] = mean, t, p
    out.loc[genes, "lfc_adj"], out.loc[genes, "t_adj"], out.loc[genes, "p_adj"] = beta[0], t_adj, p_adj
    out.loc[genes, "share_positive"] = (D > 0).mean(axis = 0)
    out["q"], out["q_adj"] = bh_adjust(out["p"].values), bh_adjust(out["p_adj"].values)
    return out, n


CONTRASTS = {"stalk_vs_tip": ("stalk_like", "tip"), "stalk_vs_other": ("stalk_like", "other"),
             "tip_vs_other": ("tip", "other"), "prolif_vs_rest": ("proliferating", "non_proliferating")}


def state_contrasts(atlas, donors, states, cycle_score, min_cells = 20, min_count = 10, min_cells_proliferating = 10):
    states = np.asarray(states).astype(str)
    sums, info = pseudobulk(atlas, donors, states, cycle_score, min_cells)
    broad = np.where(states == "proliferating", "proliferating", "non_proliferating")
    sums_broad, info_broad = pseudobulk(atlas, donors, broad, cycle_score, min(min_cells, min_cells_proliferating))
    small = (info_broad["group"] == "non_proliferating") & (info_broad["n_cells"] < min_cells)
    sums_broad, info_broad = sums_broad.loc[~small.values], info_broad.loc[~small.values].reset_index(drop = True)

    # measured = enough counts in the stalk-like / tip / other samples, or in the proliferating / non-proliferating
    # ones (so that genes expressed only in cycling cells are kept)
    main = info["group"] != "proliferating"
    measured = expressed_genes(sums.loc[main.values], info.loc[main.values], min_count)
    if (info_broad["group"] == "proliferating").sum() >= 6:
        measured = measured | expressed_genes(sums_broad, info_broad, min_count)
    logcpm, logcpm_broad = log_cpm(sums), log_cpm(sums_broad)
    gene_table = pd.DataFrame({"mean_log2cpm": logcpm.loc[main.values].values.mean(axis = 0), "measured": measured},
                              index = sums.columns)
    gene_table.index.name = "gene"

    design = []
    for name, (group_a, group_b) in CONTRASTS.items():
        table, table_info = (logcpm_broad, info_broad) if name == "prolif_vs_rest" else (logcpm, info)
        labels = broad if name == "prolif_vs_rest" else states
        try:
            result, n_donors = paired_contrast(table, table_info, group_a, group_b, measured)
        except ValueError as error:
            if name != "prolif_vs_rest":
                raise
            warnings.warn(f"Proliferation contrast skipped ({error}) The proliferation label falls back on the "
                          "cell-cycle gene lists.")
            result = pd.DataFrame(np.nan, index = sums.columns, columns = ["lfc", "t", "p", "q", "lfc_adj", "t_adj",
                                                                           "p_adj", "q_adj", "share_positive"])
            n_donors = 0
        for column in result.columns:
            gene_table[f"{column}_{name}"] = result[column]
        design.append({"contrast": name, "group_a": group_a, "group_b": group_b, "donors_with_both": n_donors,
                       "cells_a": int((labels == group_a).sum()), "cells_b": int((labels == group_b).sum()),
                       "median_library_a": float(table_info.loc[table_info["group"] == group_a, "library_size"].median()),
                       "median_library_b": float(table_info.loc[table_info["group"] == group_b, "library_size"].median())})
    return gene_table, pd.DataFrame(design)


def classify_genes(gene_table, lfc = 0.5, q = 0.05, adjusted = True):
    out = gene_table.copy()
    s = "_adj" if adjusted else ""

    def up(name, sign = 1):
        return ((sign * out[f"lfc{s}_{name}"] >= lfc) & (out[f"q{s}_{name}"] <= q)).fillna(False).values

    out["stalk_specific"] = up("stalk_vs_tip") & up("stalk_vs_other")
    out["tip_specific"] = up("stalk_vs_tip", -1) & up("tip_vs_other")
    out["angiogenic_shared"] = up("stalk_vs_other") & up("tip_vs_other") & ~out["stalk_specific"] & ~out["tip_specific"]
    if out["lfc_prolif_vs_rest"].notna().any():
        out["proliferation"] = ((out["lfc_prolif_vs_rest"] >= lfc) & (out["q_prolif_vs_rest"] <= q)).fillna(False).values
    else:
        # the proliferation contrast could not be run: known cell-cycle genes are used instead
        out["proliferation"] = out.index.isin(S_GENES + G2M_GENES) & out["measured"].values

    label = np.full(len(out), "no state preference", dtype = object)
    label[out["proliferation"].values] = "proliferation"
    label[out["angiogenic_shared"].values] = "angiogenic, not stalk-specific"
    label[out["tip_specific"].values] = "tip-specific"
    label[(out["stalk_specific"] & out["proliferation"]).values] = "stalk-specific + proliferation"
    label[(out["stalk_specific"] & ~out["proliferation"]).values] = "stalk-specific"
    label[~out["measured"].values] = "not measured"
    out["evidence_class"] = label
    return out


def cell_scores(atlas, training_genes, tip_genes = None):
    totals, gene_means = expression_summary(atlas)
    tip_genes = [gene for gene in (TIP_GENES if tip_genes is None else tip_genes) if gene not in set(training_genes)]
    tip_score, tip_used = module_score(atlas, tip_genes, totals, gene_means, seed = 101)
    s_score, s_used = module_score(atlas, S_GENES, totals, gene_means, seed = 102)
    g2m_score, g2m_used = module_score(atlas, G2M_GENES, totals, gene_means, seed = 103)
    print(f"Tip score from {len(tip_used)} genes; cell-cycle score from {len(s_used)} S and {len(g2m_used)} G2/M genes")
    return {"totals": totals, "gene_means": gene_means, "tip": tip_score, "cycle": np.maximum(s_score, g2m_score),
            "tip_genes": list(tip_used)}


def run_states(atlas, donors, stalk_genes, scores, settings, batch = None, states = None, seed = 0):
    stalk_score, used = module_score(atlas, stalk_genes, scores["totals"], scores["gene_means"], seed = seed)
    if states is None:
        states = assign_states(stalk_score, scores["tip"], scores["cycle"], settings["stalk_fraction"],
                               settings["tip_fraction"], settings["cycle_z"], batch)
    gene_table, design = state_contrasts(atlas, donors, states, scores["cycle"], settings["min_cells"], settings["min_count"],
                                         settings.get("min_cells_proliferating", 10))
    gene_table = classify_genes(gene_table, settings["lfc"], settings["q"], settings["adjusted"])
    return {"stalk_score": stalk_score, "states": np.asarray(states), "gene_table": gene_table, "design": design, "used": used}


def heldout_training_control(atlas, donors, fold_table, exclude_from_score, scores, settings, batch = None):
    rows = []
    for fold in sorted(fold_table["fold"].unique()):
        train = [g for g in fold_table.loc[fold_table["fold"] != fold, "gene"] if g not in set(exclude_from_score)]
        test = list(fold_table.loc[fold_table["fold"] == fold, "gene"])
        result = run_states(atlas, donors, train, scores, settings, batch, seed = int(fold))
        table = result["gene_table"].reindex(test)
        table.insert(0, "fold", fold)
        rows.append(table)
        print(f"  fold {fold}: stalk-like state from {len(result['used'])} training genes; "
              f"{int(table['stalk_specific'].eq(True).sum())} of {len(test)} held-out genes stalk-specific")
    out = pd.concat(rows)
    out.index.name = "gene"
    for column in ["measured", "stalk_specific", "tip_specific", "angiogenic_shared", "proliferation"]:
        out[column] = out[column].eq(True)
    out["evidence_class"] = out["evidence_class"].fillna("not measured")
    return out.reset_index()


# Evaluation of the ranking against the external labels

def build_universe(ranking, gene_table, training_genes, state_markers = ()):
    measured = gene_table[gene_table["measured"]]
    universe = ranking.merge(measured, left_on = "gene", right_index = True, how = "inner")
    universe = universe[~universe["gene"].isin(set(training_genes))]
    n_markers = int(universe["gene"].isin(set(state_markers)).sum())
    universe = universe[~universe["gene"].isin(set(state_markers))]
    needed = [column for column in ["score", "weighted_degree"] if column in universe.columns]
    if universe[needed].isna().any().any():
        print(f"  {int(universe[needed].isna().any(axis = 1).sum())} genes without score or weighted degree are left out")
        universe = universe.dropna(subset = needed)
    universe = universe.reset_index(drop = True)
    print(f"Evaluation universe: {len(universe)} genes (ranked by BfBio, measured in the atlas, training genes removed, "
          f"{n_markers} tip markers removed)")
    return universe


def _auroc(scores_rank, positive):
    n_pos = positive.sum()
    n_neg = len(positive) - n_pos
    if n_pos == 0 or n_neg == 0:
        return np.nan
    return (scores_rank[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def evaluate_ranking(universe, label_cols, scorers, ks = (100, 266), n_boot = 1000, seed = 0):
    from sklearn.metrics import average_precision_score

    rng = np.random.default_rng(seed)
    n = len(universe)
    scores = {name: universe[column].values.astype(np.float64) for name, column in scorers.items()}
    labels = {name: universe[name].values.astype(bool) for name in label_cols}

    boot = {(scorer, label): np.full(n_boot, np.nan) for scorer in scores for label in labels}
    for i in range(n_boot):
        idx = rng.integers(0, n, size = n)
        for scorer in scores:
            ranks = stats.rankdata(scores[scorer][idx])
            for label in labels:
                boot[(scorer, label)][i] = _auroc(ranks, labels[label][idx])

    reference = list(scores)[0]
    metrics, differences = [], []
    for label in labels:
        positive = labels[label]
        for scorer in scores:
            ranks = stats.rankdata(scores[scorer])
            order = np.argsort(-scores[scorer], kind = "stable")
            row = {"external_label": label, "scorer": scorer, "n_genes": n, "n_positive": int(positive.sum()),
                   "prevalence": positive.mean(), "auroc": _auroc(ranks, positive),
                   "auroc_low": np.nanquantile(boot[(scorer, label)], 0.025),
                   "auroc_high": np.nanquantile(boot[(scorer, label)], 0.975),
                   "average_precision": average_precision_score(positive, scores[scorer]) if positive.any() else np.nan}
            for k in ks:
                hits = positive[order[:k]].sum()
                row[f"precision_at_{k}"] = hits / k
                row[f"recall_at_{k}"] = hits / max(positive.sum(), 1)
            metrics.append(row)
            if scorer != reference:
                delta = boot[(reference, label)] - boot[(scorer, label)]
                point = _auroc(stats.rankdata(scores[reference]), positive) - _auroc(ranks, positive)
                differences.append({"external_label": label, "comparison": f"{reference} - {scorer}", "delta_auroc": point,
                                    "delta_low": np.nanquantile(delta, 0.025), "delta_high": np.nanquantile(delta, 0.975)})
    return pd.DataFrame(metrics), pd.DataFrame(differences)


def partial_spearman(x, y, covariates):
    table = pd.DataFrame({"x": np.asarray(x, dtype = np.float64), "y": np.asarray(y, dtype = np.float64)})
    for i, covariate in enumerate(covariates):
        table[f"c{i}"] = np.asarray(covariate, dtype = np.float64)
    table = table.dropna().rank()
    design = np.column_stack([np.ones(len(table))] + [table[c].values for c in table.columns[2:]])
    residual = lambda v: v - design @ np.linalg.lstsq(design, v, rcond = None)[0]
    rx, ry = residual(table["x"].values), residual(table["y"].values)
    rho = float(np.corrcoef(rx, ry)[0, 1])
    dof = len(table) - 2 - len(covariates)
    t = rho * np.sqrt(dof / max(1 - rho ** 2, 1e-12))
    return rho, float(2 * stats.t.sf(abs(t), dof)), len(table)


def matched_null(universe, candidates, label_cols, n_bins_degree = 10, n_bins_expression = 5, n_perm = 10000, seed = 0):
    rng = np.random.default_rng(seed)
    table = universe.copy()
    table["is_candidate"] = table["gene"].isin(set(candidates))
    degree_bin = pd.qcut(table["weighted_degree"].rank(method = "first"), n_bins_degree, labels = False)
    expression_bin = table.groupby(degree_bin)["mean_log2cpm"].transform(
        lambda v: pd.qcut(v.rank(method = "first"), min(n_bins_expression, len(v)), labels = False))
    table["bin"] = degree_bin.astype(int) * 100 + expression_bin.astype(int)

    rows = []
    for label in label_cols:
        observed = int((table["is_candidate"] & table[label]).sum())
        simulated = np.zeros(n_perm, dtype = np.int64)
        for _, group in table.groupby("bin"):
            m = int(group["is_candidate"].sum())
            if m == 0:
                continue
            good = int(group[label].sum())
            simulated += rng.hypergeometric(good, len(group) - good, m, size = n_perm)
        expected = simulated.mean()
        rows.append({"external_label": label, "candidates_in_universe": int(table["is_candidate"].sum()),
                     "observed": observed, "expected_matched": expected,
                     "fold_enrichment": observed / expected if expected > 0 else np.nan,
                     "p_empirical": (1 + (simulated >= observed).sum()) / (1 + n_perm)})
    return pd.DataFrame(rows)


def candidate_table(ranking, gene_table, candidates, understudied = (), state_markers = ()):
    columns = ["measured", "mean_log2cpm", "lfc_adj_stalk_vs_tip", "q_adj_stalk_vs_tip", "lfc_adj_stalk_vs_other",
               "q_adj_stalk_vs_other", "share_positive_stalk_vs_tip", "share_positive_stalk_vs_other",
               "lfc_adj_tip_vs_other", "q_adj_tip_vs_other", "lfc_prolif_vs_rest", "q_prolif_vs_rest",
               "stalk_specific", "tip_specific", "angiogenic_shared", "proliferation", "evidence_class"]
    table = ranking[ranking["gene"].isin(set(candidates))].merge(gene_table[columns], left_on = "gene",
                                                                 right_index = True, how = "left")
    table["in_atlas"] = table["gene"].isin(set(gene_table.index))
    table["evidence_class"] = table["evidence_class"].fillna("not measured")
    table["state_marker"] = table["gene"].isin(set(state_markers))
    table.loc[table["state_marker"], "evidence_class"] = "tip marker, not evaluated"
    table["understudied"] = table["gene"].isin(set(understudied))
    return table.sort_values("rank").reset_index(drop = True)


def select_candidates(ranking, training_genes, top_k = 266):
    """The top_k genes of the ranking that are not training genes (the candidate list of the manuscript)."""
    table = ranking[~ranking["gene"].isin(set(training_genes))].sort_values("score", ascending = False)
    return list(table["gene"].head(top_k))


def validate(atlas, donors, ranking, training_genes, candidates, settings, scores = None, fold_table = None,
             exclude_from_score = (), understudied = (), batch = None, states = None, extra_scorers = None,
             ks = (100, 266), n_boot = 1000, n_perm = 10000, seed = 0):

    if "weighted_degree" not in ranking.columns:
        raise ValueError("The ranking has no weighted degree column: give degree_col to read_ranking().")
    if scores is None:
        scores = cell_scores(atlas, training_genes)
    stalk_genes = [gene for gene in training_genes if gene not in set(exclude_from_score)]
    result = run_states(atlas, donors, stalk_genes, scores, settings, batch, states, seed)
    gene_table = result["gene_table"]

    # the markers behind the tip score are left out of the evaluation, like the training genes
    state_markers = scores.get("tip_genes", [gene for gene in TIP_GENES if gene not in set(training_genes)])
    universe = build_universe(ranking, gene_table, training_genes, state_markers)
    scorers = {"BfBio": "score", "Weighted degree": "weighted_degree"}
    scorers.update(extra_scorers or {})
    labels = ["stalk_specific", "tip_specific", "proliferation"]
    metrics, differences = evaluate_ranking(universe, labels, scorers, ks, n_boot, seed)
    matched = matched_null(universe, candidates, labels, n_perm = n_perm, seed = seed)

    # threshold-free check: does the score follow the stalk specificity of a gene, at equal degree and expression?
    specificity = np.minimum(universe["t_adj_stalk_vs_tip"], universe["t_adj_stalk_vs_other"])
    rho, p, n = partial_spearman(universe["score"], specificity, [universe["weighted_degree"], universe["mean_log2cpm"]])

    control = None
    if fold_table is not None and states is None:
        print("Positive control: held-out training genes, stalk-like state defined without them")
        control = heldout_training_control(atlas, donors, fold_table, exclude_from_score, scores, settings, batch)

    result.update({"universe": universe, "metrics": metrics, "differences": differences, "matched": matched,
                   "candidates": candidate_table(ranking, gene_table, candidates, understudied, state_markers),
                   "control": control, "state_markers": list(state_markers),
                   "specificity": {"partial_spearman": rho, "p": p, "n_genes": n}})
    return result


def summary_table(result):
    rows = []
    control = result["control"]
    if control is not None:
        measured = int(control["measured"].sum())
        rows.append({"check": "Positive control: held-out training genes that are stalk-specific in the atlas",
                     "value": f"{int(control['stalk_specific'].sum())} of {measured} measured ({len(control)} training genes)"})
    design = result["design"].set_index("contrast")
    rows.append({"check": "Donors with both stalk-like and tip pseudobulk samples",
                 "value": str(int(design.loc["stalk_vs_tip", "donors_with_both"]))})
    rows.append({"check": "Genes evaluated / stalk-specific / tip-specific / proliferation",
                 "value": f"{len(result['universe'])} / {int(result['universe']['stalk_specific'].sum())} / "
                          f"{int(result['universe']['tip_specific'].sum())} / {int(result['universe']['proliferation'].sum())}"})
    metrics = result["metrics"]
    for label in ["stalk_specific", "tip_specific", "proliferation"]:
        parts = []
        for scorer in dict.fromkeys(metrics["scorer"]):
            row = metrics[(metrics["external_label"] == label) & (metrics["scorer"] == scorer)].iloc[0]
            parts.append(f"{scorer} {row['auroc']:.3f} [{row['auroc_low']:.3f}, {row['auroc_high']:.3f}]")
        rows.append({"check": f"AUROC for {label} genes", "value": "; ".join(parts)})
    for _, row in result["differences"].iterrows():
        rows.append({"check": f"AUROC difference for {row['external_label']} genes, {row['comparison']}",
                     "value": f"{row['delta_auroc']:+.3f} [{row['delta_low']:+.3f}, {row['delta_high']:+.3f}]"})
    rows.append({"check": "Score vs stalk specificity at equal degree and expression (partial Spearman)",
                 "value": f"{result['specificity']['partial_spearman']:+.3f} (p = {result['specificity']['p']:.2g})"})
    for _, row in result["matched"].iterrows():
        rows.append({"check": f"Candidates that are {row['external_label']}: observed vs matched random sets",
                     "value": f"{int(row['observed'])} of {int(row['candidates_in_universe'])} vs {row['expected_matched']:.1f} expected "
                              f"({row['fold_enrichment']:.2f}x, p = {row['p_empirical']:.4f})"})
    classes = result["candidates"]["evidence_class"].value_counts()
    rows.append({"check": "Candidates by evidence class", "value": "; ".join(f"{name}: {n}" for name, n in classes.items())})
    return pd.DataFrame(rows)


def variant_row(name, result):
    metrics = result["metrics"].set_index(["external_label", "scorer"])
    matched = result["matched"].set_index("external_label")
    design = result["design"].set_index("contrast")
    return {"variant": name, "donors_stalk_vs_tip": int(design.loc["stalk_vs_tip", "donors_with_both"]),
            "genes_evaluated": len(result["universe"]), "stalk_specific_genes": int(result["universe"]["stalk_specific"].sum()),
            "auroc_stalk_BfBio": metrics.loc[("stalk_specific", "BfBio"), "auroc"],
            "auroc_stalk_degree": metrics.loc[("stalk_specific", "Weighted degree"), "auroc"],
            "auroc_tip_BfBio": metrics.loc[("tip_specific", "BfBio"), "auroc"],
            "auroc_proliferation_BfBio": metrics.loc[("proliferation", "BfBio"), "auroc"],
            "candidates_stalk_specific": int(matched.loc["stalk_specific", "observed"]),
            "expected_matched": matched.loc["stalk_specific", "expected_matched"],
            "p_matched": matched.loc["stalk_specific", "p_empirical"]}


# Figure

def plot_summary(metrics, candidates_table, path = None, title_note = ""):
    import matplotlib.pyplot as plt

    ink, quiet, grid = "#191919", "#666666", "#e6e6e6"
    palette = ["#257de0", "#f47230", "#00b894"]
    names = {"stalk_specific": "Stalk-specific", "tip_specific": "Tip-specific", "proliferation": "Proliferation"}
    fig, axes = plt.subplots(1, 2, figsize = (12.5, 5), gridspec_kw = {"width_ratios": [1, 1.2]})

    ax = axes[0]
    labels = [label for label in names if label in set(metrics["external_label"])]
    scorers = list(dict.fromkeys(metrics["scorer"]))[:3]
    x_min = min(0.35, metrics["auroc_low"].min() - 0.03)
    x_max = max(0.85, metrics["auroc_high"].max() + 0.03)
    for j, scorer in enumerate(scorers):
        for i, label in enumerate(labels):
            row = metrics[(metrics["external_label"] == label) & (metrics["scorer"] == scorer)].iloc[0]
            y = i + (j - (len(scorers) - 1) / 2) * 0.24
            ax.plot([row["auroc_low"], row["auroc_high"]], [y, y], color = palette[j], linewidth = 2, solid_capstyle = "round")
            ax.plot(row["auroc"], y, "o", color = palette[j], markersize = 8, markeredgecolor = "white", markeredgewidth = 1.5,
                    label = scorer if i == 0 else None)
            ax.text(x_max + 0.012, y, f"{row['auroc']:.2f}", va = "center", ha = "left", fontsize = 9, color = ink)
    ax.axvline(0.5, color = quiet, linewidth = 1, linestyle = (0, (3, 3)))
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels([names[label] for label in labels], fontsize = 10, color = ink)
    ax.set_ylim(len(labels) - 0.45, -0.75)
    ax.set_xlim(x_min, x_max)
    ax.set_xlabel("AUROC, with 95% bootstrap interval (dashed line: chance)", fontsize = 10, color = ink)
    ax.set_title("Does the ranking recover the genes labelled in the atlas?", fontsize = 11, color = ink, loc = "left", pad = 30)
    ax.legend(frameon = False, fontsize = 9, loc = "lower left", bbox_to_anchor = (-0.02, 1.0), ncol = len(scorers),
              handletextpad = 0.3, columnspacing = 1.2)

    ax = axes[1]
    shown = candidates_table[candidates_table["measured"].eq(True)]
    if "state_marker" in shown.columns:
        shown = shown[~shown["state_marker"].eq(True)]
    x, y = shown["lfc_adj_stalk_vs_tip"], shown["lfc_adj_stalk_vs_other"]
    stalk, prolif = shown["stalk_specific"].eq(True), shown["proliferation"].eq(True) & ~shown["stalk_specific"].eq(True)
    rest = ~stalk & ~prolif
    ax.scatter(x[rest], y[rest], s = 30, color = "#b3b3b3", edgecolor = "white", linewidth = 0.8, zorder = 3,
               label = f"No stalk specificity ({int(rest.sum())})")
    ax.scatter(x[prolif], y[prolif], s = 46, marker = "^", facecolor = "white", edgecolor = ink, linewidth = 1.3, zorder = 4,
               label = f"Proliferation-associated ({int(prolif.sum())})")
    ax.scatter(x[stalk], y[stalk], s = 36, color = ink, edgecolor = "white", linewidth = 0.8, zorder = 5,
               label = f"Stalk-specific ({int(stalk.sum())})")
    ax.axhline(0, color = quiet, linewidth = 1)
    ax.axvline(0, color = quiet, linewidth = 1)
    named = shown[shown["understudied"].eq(True)].sort_values("lfc_adj_stalk_vs_other")
    if len(named) > 0:
        x_low, x_high = ax.get_xlim()
        y_low, y_high = ax.get_ylim()
        x_text = x_high + 0.04 * (x_high - x_low)
        slots = np.linspace(y_low + 0.04 * (y_high - y_low), y_high - 0.04 * (y_high - y_low), len(named)) if len(named) > 1 else [0.5 * (y_low + y_high)]
        for slot, (_, row) in zip(slots, named.iterrows()):
            ax.plot([row["lfc_adj_stalk_vs_tip"], x_text], [row["lfc_adj_stalk_vs_other"], slot], color = "#b3b3b3", linewidth = 0.7,
                    zorder = 2, clip_on = False)
            ax.text(x_text, slot, " " + row["gene"], va = "center", ha = "left", fontsize = 8, color = ink)
        ax.set_xlim(x_low, x_high)
        ax.set_ylim(y_low, y_high)
    ax.set_xlabel("log2 fold change, stalk-like vs tip cells", fontsize = 10, color = ink)
    ax.set_ylabel("log2 fold change, stalk-like vs other endothelial cells", fontsize = 10, color = ink)
    ax.set_title(f"The {len(candidates_table)} candidates in the atlas ({len(shown)} evaluated)", fontsize = 11, color = ink,
                 loc = "left", pad = 30)
    ax.legend(frameon = False, fontsize = 9, loc = "lower left", bbox_to_anchor = (-0.02, 1.0), ncol = 3, handletextpad = 0.3,
              columnspacing = 1.2)

    for ax in axes:
        ax.grid(color = grid, linewidth = 0.8, zorder = 0)
        ax.set_axisbelow(True)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
        for side in ["left", "bottom"]:
            ax.spines[side].set_color("#b3b3b3")
        ax.tick_params(colors = quiet, labelsize = 9)
    axes[0].grid(axis = "y", visible = False)
    if title_note:
        fig.suptitle(title_note, fontsize = 11, color = ink, fontweight = "bold", x = 0.01, ha = "left")
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi = 200, bbox_inches = "tight")
    return fig


# Synthetic data, only to try the notebook before downloading an atlas (DEMO = True)

def make_demo(n_donors = 40, cells_per_donor = (150, 500), n_null_genes = 3000, ranking = "informative", seed = 1):
    rng = np.random.default_rng(seed)
    training = [f"TRAIN{i:02d}" for i in range(1, 51)]
    hidden_stalk = [f"STALK{i:03d}" for i in range(1, 151)]
    tip = list(dict.fromkeys(TIP_GENES)) + [f"TIP{i:03d}" for i in range(1, 101)]
    shared = [f"ANGIO{i:03d}" for i in range(1, 101)]
    cycle = list(dict.fromkeys(S_GENES + G2M_GENES)) + [f"PROLIF{i:03d}" for i in range(1, 101)]
    null = [f"GENE{i:04d}" for i in range(1, n_null_genes + 1)]
    genes = np.array(training + hidden_stalk + tip + shared + cycle + null)
    n_genes = len(genes)
    pos = pd.Series(np.arange(n_genes), index = genes)

    base = rng.normal(-9.0, 1.3, size = n_genes)
    effects = {state: np.zeros(n_genes) for state in ["stalk", "tip", "cycle"]}
    effects["stalk"][pos[training + hidden_stalk].values] = rng.uniform(0.7, 1.3, size = 200)
    effects["tip"][pos[tip].values] = rng.uniform(0.7, 1.3, size = len(tip))
    both = rng.uniform(0.6, 1.0, size = len(shared))
    effects["stalk"][pos[shared].values], effects["tip"][pos[shared].values] = both, both
    effects["cycle"][pos[cycle].values] = rng.uniform(1.0, 1.8, size = len(cycle))

    blocks, donor_of, identity_of, cycling_of = [], [], [], []
    for d in range(n_donors):
        n_cells = int(rng.integers(cells_per_donor[0], cells_per_donor[1]))
        proportions = rng.dirichlet([3, 3, 12])
        identity = rng.choice(["stalk", "tip", "other"], size = n_cells, p = proportions)
        cycling = rng.random(n_cells) < np.where(identity == "stalk", 0.15, 0.04)
        activity = rng.uniform(0.6, 1.4, size = n_cells)
        log_mu = base[None, :] + rng.normal(0, 0.35, size = n_genes)[None, :]
        log_mu = log_mu + (identity == "stalk")[:, None] * activity[:, None] * effects["stalk"][None, :]
        log_mu = log_mu + (identity == "tip")[:, None] * activity[:, None] * effects["tip"][None, :]
        log_mu = log_mu + cycling[:, None] * effects["cycle"][None, :]
        p = np.exp(log_mu)
        p = p / p.sum(axis = 1, keepdims = True)
        depth = rng.lognormal(8.3, 0.4, size = n_cells)
        mu = p * depth[:, None]
        blocks.append(sp.csr_matrix(rng.poisson(mu * rng.gamma(4.0, 0.25, size = mu.shape)).astype(np.float32)))
        donor_of += [f"donor_{d + 1:02d}"] * n_cells
        identity_of += list(identity)
        cycling_of += list(cycling)
    counts = sp.vstack(blocks).tocsr()
    obs = pd.DataFrame({"patient": donor_of, "simulated_identity": identity_of, "simulated_cycling": cycling_of},
                       index = [f"cell_{i}" for i in range(counts.shape[0])])
    atlas = {"counts": counts, "genes": genes, "obs": obs, "kind": "counts"}

    weighted_degree = np.exp(0.6 * (base - base.mean()) / base.std() + rng.normal(0, 0.8, size = n_genes) + 4)
    log_score = -5.5 + 0.45 * np.log(weighted_degree) / np.log(weighted_degree).std() + rng.normal(0, 0.35, size = n_genes)
    if ranking == "informative":
        boosted = rng.choice(hidden_stalk, size = 75, replace = False)
        log_score[pos[list(boosted)].values] += 1.2
    elif ranking == "proliferation":
        log_score[pos[[g for g in cycle if g.startswith("PROLIF")]].values] += 1.2
    elif ranking != "degree_only":
        raise ValueError("ranking must be 'informative', 'degree_only' or 'proliferation'")
    ranking_table = pd.DataFrame({"Gene": genes, "Score": 10 ** log_score, "Weighted_degree": weighted_degree})
    ranking_table = ranking_table[~ranking_table["Gene"].isin(training)]
    ranking_table = pd.concat([ranking_table, pd.DataFrame({"Gene": ["NOT_IN_ATLAS_1", "NOT_IN_ATLAS_2"],
                                                            "Score": [1e-3, 1e-7], "Weighted_degree": [900.0, 3.0]})])
    fold_table = pd.DataFrame({"gene": training, "fold": np.repeat(np.arange(1, 6), 10), "random_state": 42})
    truth = pd.DataFrame({"gene": genes, "planted": np.select(
        [np.isin(genes, training), np.isin(genes, hidden_stalk), np.isin(genes, tip), np.isin(genes, shared),
         np.isin(genes, cycle)], ["training", "stalk", "tip", "shared", "proliferation"], default = "none")})
    return {"atlas": atlas, "ranking": ranking_table, "training_genes": training, "fold_table": fold_table, "truth": truth}
