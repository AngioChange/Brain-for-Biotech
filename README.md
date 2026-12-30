Brain-for-Biotech (BfBio) is a graph-based tool built for gene prioritization. Based on a Personalized PageRank (PPR) [1,2] algorithm applied on an integrated network of different omics datasets and publicly available gene-gene/protein-protein interaction databases, it allows to infer biological functions in genes for which is was not known before based on a *guilt-by-association* principle. BfBio ranks all the genes in the biological network according to their connectivity with *seed genes*, i.e. genes already studied and characterized in a specific context.

[1] Brin S, Page L. The anatomy of a large-scale hypertextual Web search engine. *Computer Networks and ISDN Systems.* 1998 Apr;**30**(1):107-17. doi:10.1016/S0169-7552(98)00110-X.

[2] Page L, Brin S, Motwani R, Winograd T. The PageRank Citation Ranking: Bringing Order to the Web. *Stanford Digital Library Technologies Project.* 1998. doi:10.1.1.31.1768.

We describe BfBio in the following preprint: [BfBio: a graph-based tool for the prediction of Angiogenic Stalk Cell genes using a Personalized PageRank algorithm.](https://www.biorxiv.org/content/10.64898/2026.08.23.746493v3)

# Installation
In order to install BfBio, you will need to clone this repository:

```
git clone https://github.com/AngioChange/Brain-for-Biotech
cd Brain-for-Biotech
```
The easiest way to prepare the environment with all required packages is to use [conda](docs.conda.io/projects/conda/en/latest/user-guide/install/index.html). You can create the proper environment with:

```
conda env create -n BfBio -f BfBio.yaml
```
Remember to activate your environment before running the scripts and notebooks!
```
conda activate BfBio
```

# Main functionalities of BfBio
## Performing gene prioritization
BfBio's purpose is to predict the functional roles of under-annotated genes by extracting patterns from complex biological networks. Even though the networks described in the preprint have been built to identify genes important for vascular endothelial cells (EC), but BfBio's framework can be applied to any other specific biological process as long as relevant co-expression datasets, protein-protein interaction (PPI) databases and training genes are available. 

## Building and integrating networks
BfBio builds its networks from two kinds of sources.

- **Databases.** STRING, GeneCards, ConsensusPathDB and BioGRID are turned into weighted networks in `Processing the annotation-based databases.ipynb`. For STRING, several thresholds on the combined score can be benchmarked, with or without the text-mining channel.
- **Expression datasets.** The R scripts `Data_Preparation.R` and `Network_Analysis4Omics.R`, called from `Processing the omics datasets.ipynb`, turn each expression dataset into co-expression networks: two genes are linked when the absolute value of their Pearson correlation exceeds a threshold, and several thresholds can be benchmarked.

`Merging networks.ipynb` then combines one database network and one co-expression network into an integrated network with the `merge()` function of `scripts/useful_functions.py`. The integrated network is the union of the nodes and edges of the two layers. Each layer has an explicit weight (`ppi_weight` and `omics_weight`, both 1 by default), and an edge present in both layers receives the sum of its two weights.

**Input files.** By default the database files are read from the `databases/` folder: `9606.protein.links.v12.0.txt`, `9606.protein.links.detailed.v12.0.txt` and `9606.protein.info.v12.0.txt` for STRING, `BIOGRID-ALL-4.4.246.tab3.zip` for BioGRID and `ConsensusPathDB_human_PPI` for ConsensusPathDB. They can be downloaded from the websites of these databases.

**GeneCards.** GeneCards data were obtained under a non-commercial use agreement and cannot be redistributed: the GeneCards network and the alias file derived from GeneCards are not part of this repository. To rebuild the network, request the data from [GeneCards](https://www.genecards.org), set `path_original_GeneCards_data` in the GeneCards cell of `Processing the annotation-based databases.ipynb` to the folder that holds the `.json` files, and run that cell: it builds the network file and the graph `graphs/databases/graph_GeneCards.graphml`. GeneCards is not required to run BfBio: the integrated network described in the manuscript combines STRING and one co-expression network. The alias file `PubmedSearch/Aliases.csv` has two columns, `genes` (gene symbol) and `aliases` (a list of aliases); any table with these two columns can be used in its place.

## Evaluating a prioritization
The quality of a ranking is measured by how well it recovers training genes that were held out. The workflow is in `Matched and nested evaluation.ipynb`.

- **Shared folds.** The training genes are split once into five folds with `make_folds()`. The assignment is saved in `TrainingGenes/fold_assignments.csv` and read by every notebook and by the R script, so that all networks and all methods hold out the same genes.
- **Nested cross-validation.** `nested_cv_pagerank()` selects the damping factor, and the network when several are compared, in an inner cross-validation on the training folds only, and applies the selected configuration once to each outer fold.
- **Matched comparison of networks.** Networks do not contain the same genes. They can be compared on the training genes and on the candidate genes that all of them contain (`common_valid_genes()`, `common_universe()`). `map_genes_to_graph()` reports which node each training gene was matched to in each network.
- **Metrics.** For each fold: AUROC, area under the precision-recall curve, precision and recall among the first K candidates, and mean and median rank of the held-out genes.
- **Paired statistics.** `paired_comparison()` compares two methods or two networks on the same folds, with the corrected resampled t-test and the Wilcoxon signed-rank test.

## Comparing BfBio with baselines and other methods
- **Network baselines.** `run_baseline()` ranks the candidates by weighted degree, by the sum of the weights of their edges to the training genes (direct neighbors), or by the PageRank without personalization, on the same folds and the same candidates as PPR (`Matched and nested evaluation.ipynb`).
- **Random forest and support vector machine.** `nested_cv_classifier()` trains both classifiers on the rows of the weighted adjacency matrix, in the same nested design and on the same folds. Genes outside the training list are unlabeled, so each fit trains several models on the training genes and on an equal number of unlabeled genes drawn at random (`Benchmark RF.ipynb`, `Benchmark SVM.ipynb`).
- **PageRank without personalization.** `Benchmark simple PageRank.ipynb` ranks the genes of a network without training genes.
- **Web-based tools.** `Preprocessing external tools benchmark.ipynb` writes, for each fold, the gene lists to paste into GeneMANIA and ToppNet. Once the tools have been run by hand, `heldout_recovery()` counts the held-out training genes among the first K genes returned by each tool, at the same list sizes as BfBio.

## Assessing the candidate genes
A PPR ranking is continuous and does not by itself say where the candidates stop. In a network, highly connected genes also receive a high score from almost any set of training genes. The section "Statistical basis for the candidate selection" of `BfBio_workflow.ipynb` therefore provides:

- **A degree-matched null model.** `empirical_pvalues()` draws random sets of genes with the same weighted-degree profile as the training genes (10,000 by default) and gives each gene an empirical P value and a Benjamini-Hochberg q-value. The result is saved with the score and the weighted degree of every gene in `PPR_full_ranking_empirical_p_<dataset>_<process>.csv`.
- **Sensitivity to the cut-off.** The number of genes selected at neighboring score cut-offs.
- **Stability.** `seed_subset_stability()` runs the ranking again with random subsets of the training genes and reports how often each gene stays at the top of the ranking.

A list of candidates defined by rank is a list of hypotheses. We recommend reporting the P values and q-values next to it.

## Over-representation analysis
`Enrichr_API_background()` tests a gene list for the over-representation of gene sets, such as Gene Ontology terms, with [Enrichr](https://maayanlab.cloud/Enrichr/), using the genes of the network as background (Fisher's exact test, Benjamini-Hochberg adjustment). In `BfBio_workflow.ipynb`, the significant terms of the top-ranked genes are compared with those of the training genes. This comparison describes the functional coherence of the two lists; it is not a measure of predictive performance.

## Fetching relevant Pubmed publications through text mining
Although most human protein coding genes have functional annotations in databases, such as [GeneCards](www.genecards.org), many remain poorly characterized. Considering there is a daunting and constant need for new drugs, these poorly characterized genes represent a potential goldmine for knowledge gain and drug discovery. To investigate whether the predicted targets are underexplored or already well defined in the context of interest, we have written a script, based on the existing [Biopython](www.biopython.org) library, to look for relevant PubMed publications associated with the predicted genes. 

The search can be limited to a publication date (`MAX_PUBLICATION_DATE`), so that a screen can be repeated. Each gene is searched in titles and abstracts under its symbol and under each of its aliases (`PubmedSearch/Aliases.csv`), alone and together with each keyword, and the unique PubMed identifiers are counted. Aliases are used as listed, without disambiguation: an ambiguous alias inflates the count of a gene.

## Examining a ranking in independent single-cell data
`External validation.ipynb`, with the functions of `scripts/external_validation_functions.py`, examines a ranking in a single-cell atlas that was not used to build it. It needs the `anndata` package, the ranking file `PPR_full_ranking_empirical_p_<dataset>_<process>.csv`, the fold file and an atlas in `.h5ad` format with a donor annotation for each cell.

- **Cell states.** Cells are assigned to states from gene-set scores computed in the atlas itself: a state defined by the training genes, a state defined by marker genes of a contrasting state (tip cells in the manuscript), proliferating cells and other cells.
- **Comparisons within donors.** Expression is summed per donor and state, and every comparison is made within donors, so that the donors are the replicates. Each gene is then labeled as specific to a state or not.
- **Three analyses.** A positive control in which held-out training genes are tested like any other gene; the AUROC of the whole ranking against these labels, next to the weighted degree; and the number of labeled genes among the candidates, compared with random gene sets matched on weighted degree and expression level.

In the manuscript this notebook is applied to the pan-cancer atlas of tumor endothelial cells of Li et al. (2024), available from Zenodo (record 11473718).

## Notebooks
The notebooks available from this GitHub describe several frameworks, such as BfBio's main workflow, the preprocessing of the annotation-based databases considered in this work, or several benchmarking procedures. Feel free to adapt them to your needs. 

The table lists them in the order in which they are usually run.

| Notebook | What it does |
|---|---|
| `Processing the omics datasets.ipynb` | Prepares the expression matrices and builds the co-expression networks at several correlation thresholds |
| `Processing the annotation-based databases.ipynb` | Builds the database networks and benchmarks them; STRING score thresholds, with or without text-mining |
| `Benchmark omics.ipynb` | Benchmarks the co-expression networks: correlation threshold and damping factor |
| `Benchmark ppis.ipynb` | Benchmarks the database networks |
| `Merging networks.ipynb` | Combines a database network and a co-expression network into an integrated network |
| `Matched and nested evaluation.ipynb` | Nested cross-validation, matched comparison of networks, network baselines and paired statistics |
| `BfBio_workflow.ipynb` | Main workflow: final ranking, null model and sensitivity of the candidate list, over-representation analysis, preparation of the PubMed search |
| `Benchmark RF.ipynb`, `Benchmark SVM.ipynb` | Random forest and support vector machine in the nested design |
| `Benchmark simple PageRank.ipynb` | PageRank without personalization |
| `Preprocessing external tools benchmark.ipynb` | Gene lists for GeneMANIA and ToppNet, and recovery of held-out genes by these tools |
| `External validation.ipynb` | Examination of a ranking in an independent single-cell atlas |
