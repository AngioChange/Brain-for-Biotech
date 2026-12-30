import argparse
import itertools
import json
import gc
import networkx as nx
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import random
import requests
import scipy.sparse as sp
import seaborn as sns
import time
from matplotlib.ticker import MaxNLocator
from scipy import stats
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc
from tqdm import tqdm



def evaluate_fold(test_genes, ppr_scores_with_gene_names, k=100):
    # 1. Sort genes by PPR scores
    sorted_genes = sorted(ppr_scores_with_gene_names.items(), key=lambda x: x[1], reverse=True)
    ranked_genes = [gene for gene, score in sorted_genes]
    
    # 2. Compute ranks of test genes
    ranks = [ranked_genes.index(gene) + 1 for gene in test_genes if gene in ranked_genes]
    
    # Mean and median rank
    mean_rank = sum(ranks) / len(ranks) if ranks else None
    median_rank = sorted(ranks)[len(ranks) // 2] if ranks else None
    
    # Precision@k and Recall@k
    top_k_genes = ranked_genes[:k]
    precision_at_k = len([gene for gene in test_genes if gene in top_k_genes]) / k
    recall_at_k = len([gene for gene in test_genes if gene in top_k_genes]) / len(test_genes)
    
    # AUC-ROC and AUC-PR
    y_true = [1 if gene in test_genes else 0 for gene in ranked_genes]
    y_scores = [ppr_scores_with_gene_names[gene] for gene in ranked_genes]
    auc_roc = roc_auc_score(y_true, y_scores) if any(y_true) else None
    precision, recall, _ = precision_recall_curve(y_true, y_scores)
    auc_pr = auc(recall, precision) if any(y_true) else None
    
    return {
        "mean_rank": mean_rank,
        "median_rank": median_rank,
        "precision_at_k": precision_at_k,
        "recall_at_k": recall_at_k,
        "auc_roc": auc_roc,
        "auc_pr": auc_pr,  
        "n_candidates": len(ranked_genes),
        "prevalence": sum(y_true) / len(ranked_genes) if ranked_genes else None
    }

def run_page_rank(df, graph , k, folds, valid_genes):
    fold_evaluations = []
    for fold_idx, (train_idx, test_idx) in enumerate(folds):
        fold = fold_idx + 1
        print(f"Processing Fold {fold}...")
    
        train_genes = [valid_genes[i] for i in train_idx]  # Training set (seed nodes)
        test_genes = [valid_genes[i] for i in test_idx]    # Test set
    
        # Build the personalization vector (1 for training genes, 0 for others)
        personalization = {node: 0 for node in graph.nodes}
        for node, data in graph.nodes(data=True):
            if 'name' in data and data['name'] in train_genes:
                personalization[node] = 1.0
    
        # Normalize the personalization vector
        total = sum(personalization.values())
        personalization = {k: v / total for k, v in personalization.items()}
    
        # Run Personalized PageRank
        ppr_scores = nx.pagerank(graph, alpha=df, personalization=personalization)
    
        ppr_scores_with_gene_names = {
            graph.nodes[node]['name']: score
            for node, score in ppr_scores.items()
            if 'name' in graph.nodes[node] and graph.nodes[node]['name'] not in train_genes # Ensure the node has a 'name' attribute
        }
        
        evaluation = evaluate_fold(test_genes, ppr_scores_with_gene_names, k=k)
        fold_evaluations.append({"fold": fold, **evaluation})
    return fold_evaluations



def run_page_rank_omics(df, graph , folds, valid_genes , k = 100, universe = None):
    fold_evaluations = []
    for fold_idx, (train_idx, test_idx) in enumerate(folds):
        fold = fold_idx + 1
        
        train_genes = [valid_genes[i] for i in train_idx]  # Training set (seed nodes)
        test_genes = [valid_genes[i] for i in test_idx]    # Test set
    
        # Build the personalization vector (1 for training genes, 0 for others)
        personalization = {node: 0 for node in graph.nodes}
        for node, data in graph.nodes(data=True):
            if 'name' in data and data['name'] in train_genes:
                personalization[node] = 1.0
    
        # Normalize the personalization vector
        total = sum(personalization.values())
        personalization = {k: v / total for k, v in personalization.items()}
    
        # Run Personalized PageRank
        ppr_scores = nx.pagerank(graph, alpha=df, personalization=personalization)
    
         # remove training genes from the page rank scores
        ppr_scores_filtered = {
            graph.nodes[node]['name']: score
            for node, score in ppr_scores.items()
            if 'name' in graph.nodes[node] and graph.nodes[node]['name'] not in train_genes 
            and (universe is None or graph.nodes[node]['name'] in universe)  
        }
       
        evaluation = evaluate_fold(test_genes, ppr_scores_filtered, k=k)
        fold_evaluations.append({"fold": fold, **evaluation})
    return fold_evaluations


def run_page_rank_databases(df, graph ,folds, valid_genes, k=100, universe = None):
    fold_evaluations = []
    for fold_idx, (train_idx, test_idx) in enumerate(folds):
        fold = fold_idx + 1
        train_genes = [valid_genes[i] for i in train_idx]  # Training set (seed nodes)
        test_genes = [valid_genes[i] for i in test_idx]    # Test set
    
        # Build the personalization vector (1 for training genes, 0 for others)
        personalization = {node: 0 for node in graph.nodes}
        for node  in graph.nodes(data=False):
            if node in train_genes:
                personalization[node] = 1.0
    
        # Normalize the personalization vector
        total = sum(personalization.values())
        personalization = {k: v / total for k, v in personalization.items()}
    
        # Run Personalized PageRank
        ppr_scores = nx.pagerank(graph, alpha=df, personalization=personalization , weight="weight")

        ppr_scores_filtered = {
            gene: score
            for gene, score in ppr_scores.items()
            if gene not in train_genes # Ensure the node not in the training genes
            and (universe is None or gene in universe)  
        }
        evaluation = evaluate_fold(test_genes, ppr_scores_filtered, k=k)
        fold_evaluations.append({"fold": fold, **evaluation})
    return fold_evaluations



def predict_all(df , graph , valid_genes):
    personalization = {node: 0 for node in graph.nodes}
    for node in graph.nodes(data=False):
        if node in valid_genes:
            personalization[node] = 1.0
    
    # Normalize the personalization vector
    total = sum(personalization.values())
    personalization = {k: v / total for k, v in personalization.items()}
    
    # Run Personalized PageRank
    ppr_scores = nx.pagerank(graph, alpha=df, personalization=personalization , weight="weight")

    df = pd.DataFrame(list(ppr_scores.items()), columns=["Gene", "Score"])
    df = df.sort_values(by="Score", ascending=False)
    
    df["Label"] = df["Gene"].apply(lambda gene: 1 if gene in valid_genes else 0)
    
    return df



def merge(ppi_graph, omics_graph, ppi_weight = 1.0, omics_weight = 1.0):
    merged_graph = nx.Graph()  # Use DiGraph() if your graph is directed

    # Add edges and weights from the BioGRID graph
    for u, v, data in ppi_graph.edges(data=True):
        weight = data.get('weight')  # Default weight is 1 if not present
        weight = ppi_weight * weight  # relative contribution of the PPI layer (1.0 = original)
        if merged_graph.has_edge(u, v):
            merged_graph[u][v]['weight'] += weight  # Combine weights
        else:
            merged_graph.add_edge(u, v, weight=weight)
    
    n_ppi_edges = merged_graph.number_of_edges()
    n_shared_edges = 0
    for u, v  in omics_graph.edges(data=False):
        weight = 1  # Default weight is 1 if not present
        weight = omics_weight * weight  # relative contribution of the co-expression layer (1.0 = original)
        u = omics_graph.nodes[u]['name']
        v = omics_graph.nodes[v]['name']
        if merged_graph.has_edge(u, v):
            merged_graph[u][v]['weight'] += weight  # Combine weights
            n_shared_edges += 1
        else:
            merged_graph.add_edge(u, v, weight=weight)
            
    print(f"Edges from the PPI graph only: {n_ppi_edges - n_shared_edges}")
    print(f"Edges from the omics graph only: {merged_graph.number_of_edges() - n_ppi_edges}")
    print(f"Edges supported by both graphs: {n_shared_edges}")
    return merged_graph


def permutations_predict_all(interest, out_dir, merged_graph):
    genes = list(merged_graph.nodes())
    shuffled_genes = genes[:]
    print("Predicting in real graph real genes")

    predictions = predict(alpha, merged_graph, genes_of_interest[interest])
    out_file = f"{out_dir}/PageRank_predictions_real_graph_real_genes_{interest}.csv"
    predictions.to_csv(out_file, index = False)

    for i in range(10):
        print(f"Running permutation {i+1}")
        random.shuffle(shuffled_genes)

        # Relabel nodes with shuffled gene names
        shuffled_graph = merged_graph.copy()

        # Try edge swapping with decreasing swap numbers until successful
        max_swaps = len(merged_graph.edges())
        for swap_factor in [5, 3, 2, 1]:
            try:
                nswap = max_swap * swap_factor
                nx.double_edge_swap(shuffle_graph, nswap = nswap, max_tries = nswap*10)
                print(f"Successfully swapped with factor {swap_factor}")
                break
            except nx.NetworkXError:
                print(f"Swap factor {swap_factor} failed, trying smaller factor ...")
                continue
            else:
                print("Warning:  Could not perform edge swapping, using original graph structure")

            sampled_genes = random.sample(shuffled_genes, n_sample_genes[interest])

            print("Predicting in shuffled graph shuffled genes")
            predictions = predict(alpha, shuffled_graph, sampled_genes)
            out_file = f"{out_dir}/PageRank_predictions_perm_graph_perm_genes_{i+1}_{interest}.csv"
            predictions.to_csv(out_file, index = False)

            print("Predicting in real graph shuffled genes")
            predictions = predict(alpha, merged_graph, sampled_genes)
            out_file = f"{out_dir}/PageRank_predictions_real_graph_perm_genes_{i+1}_{interest}.csv"
            predictions.to_csv(out_file, index = False)

            print("Predicting in shuffled graph real genes")
            predictions = predict(alpha, shuffled_graph, genes_of_interest[interest])
            out_file = f"{out_dir}/PageRank_predictions_perm_graph_real_genes_{i+1}_{interest}.csv"
            predictions.to_csv(out_file, index = False)

            del shuffled_graph
            gc.collect()
    



def permutations_predict_test(process, alpha, out_dir, merged_graph, valid_genes):
    genes = list(merged_graph.nodes())
    shuffled_genes = genes[:]

    for i in range(10):
        print(f"Running permutation {i+1}")

        predictions = predict_in_test(alpha, merged_graph, valid_genes)
        out_file = f"{out_dir}/Real_data/PageRank_predictions_in_test_real_graph_real_genes_{i+1}_{process}.csv"
        predictions.to_csv(out_file, index = False)

        # Relabel nodes with shuffled gene names
        shuffled_graph = merged_graph.copy()

        # Try edge swapping with decreasing swap numbers until it's successful
        max_swaps = len(merged_graph.edges())
        for swap_factor in [5, 3, 2, 1]:
            try:
                nswap = max_swaps * swap_factor
                nx.double_edge_swap(shuffled_graph, nswap = nswap, max_tries = nswap * 10)
                print(f"Successfully swapped with factor {swap_factor}")
                break
            except nx.NetworkXError:
                print(f"Swap factor {swap_factor} failed, trying smaller factor ...")
                continue
        else:
            print("Warning: Could not perform edge swapping, using original graph structure")

        sampled_genes = random.sample(shuffled_genes, len(valid_genes))

        print("Predicting in shuffled graph shuffled genes")
        predictions = predict_in_test(alpha, shuffled_graph, sampled_genes)
        out_file = f"{out_dir}/Perm_graph_perm_genes/PageRank_predictions_in_test_perm_graph_perm_genes_{i+1}_{process}.csv"
        predictions.to_csv(out_file, index = False)

        print("Predicting in real graph shuffled genes")
        predictions = predict_in_test(alpha, merged_graph, sampled_genes)
        out_file = f"{out_dir}/Real_graph_perm_genes/PageRank_predictions_in_test_real_graph_perm_genes_{i+1}_{process}.csv"
        predictions.to_csv(out_file, index = False)

        print("Predicting in shuffled graph real genes")
        predictions = predict_in_test(alpha, shuffled_graph, valid_genes)
        out_file = f"{out_dir}/Perm_graph_real_genes/PageRank_predictions_in_test_perm_graph_real_genes_{i+1}_{process}.csv"
        predictions.to_csv(out_file, index = False)

        del shuffled_graph
        gc.collect()


    
def predict_in_test(df, graph, valid_genes):
    # split valid genes into 80/20 train/test split
    # first copy valid genes and permute them
    shuffled_genes = valid_genes[:]
    np.random.shuffle(shuffled_genes)
    train_genes = shuffled_genes[:int(len(shuffled_genes) * 0.8)]
    test_genes = shuffled_genes[int(len(shuffled_genes) * 0.8):]
    
    # run PageRank on the graph with the train genes as personalization
    personalization = {node: 0 for node in graph.nodes}
    for node in graph.nodes(data = False):
        if node in train_genes:
            personalization[node] = 1.0

    # Normalize the personalization vector
    total = sum(personalization.values())
    personalization = {k: v / total for k, v in personalization.items()}

    # Run the PPR algorithm
    ppr_scores = nx.pagerank(graph, alpha = df, personalization = personalization, weight = "weight")
                             
    # Filter the scores to only include test genes
    ppr_scores_filtered = {
        gene: score
        for gene, score in ppr_scores.items()
        if gene in test_genes # Ensure the node is in the test genes
    }

    # Create a DataFrame with the scores
    df = pd.DataFrame(list(ppr_scores_filtered.items()), columns = ["Gene", "Score"])
    df = df.sort_values(by = "Score", ascending = False)
    df["Label"] = df["Gene"].apply(lambda gene: 1 if gene in test_genes else 0)
    return df
            


def analyse(merged_graph, genes, universe = None, fold_file = None):
    n_nodes = len(merged_graph.nodes())
    n_edges = len(merged_graph.edges())
    
    valid_genes = [node for node in merged_graph.nodes(data=False) if node in genes] 
    valid_genes, folds = make_folds(valid_genes, n_splits = 5, random_state = 42, fold_file = fold_file)

    all_results = []
    k = 100
    damping_factors = np.round(np.arange(0.1, 1, 0.1), 1) 
    for df in tqdm(damping_factors, desc = "Applying damping factors ..."):
        fold_evaluations = run_page_rank_databases(df, merged_graph, folds, valid_genes , k, universe)  # universe added
    
        # Collect results for each fold
        for eval_result in fold_evaluations:
            # Add damping factor and fold to the result
            eval_result['damping_factor'] = df
            # Append to the results list
            all_results.append(eval_result)

    results_df = pd.DataFrame(all_results)
    average_results_per_damping_factor = results_df.groupby("damping_factor").mean()
    average_results_per_damping_factor['n_nodes'] = n_nodes
    average_results_per_damping_factor['n_edges'] = n_edges
    average_results_per_damping_factor['n_tr_genes'] = len(valid_genes)
    average_results_per_damping_factor = average_results_per_damping_factor.sort_values(by=[ "auc_roc"], ascending=[False])
    # Reset index for cleaner display
    average_results_per_damping_factor = average_results_per_damping_factor.reset_index()
    return average_results_per_damping_factor



# Enrichr API Function for Manhattan Plot and Bar Chart
# Takes a gene list and Enrichr libraries as input
# Finds ALL significantly enriched pathways
def Enrichr_API(enrichr_gene_list, all_libraries):

    all_terms = []
    all_pvalues =[] 
    all_adjusted_pvalues = []

    for library_name in all_libraries : 
        ENRICHR_URL = 'https://maayanlab.cloud/Enrichr/addList'
        genes_str = '\n'.join(enrichr_gene_list)
        description = ''
        payload = {
            'list': (None, genes_str),
            'description': (None, description)
        }

        response = requests.post(ENRICHR_URL, files=payload)
        if not response.ok:
            raise APIFailure

        data = json.loads(response.text)
        time.sleep(0.5)
        ENRICHR_URL = 'https://maayanlab.cloud/Enrichr/enrich'
        query_string = '?userListId=%s&backgroundType=%s'
        user_list_id = data['userListId']
        short_id = data["shortId"]
        gene_set_library = library_name
        response = requests.get(
            ENRICHR_URL + query_string % (user_list_id, gene_set_library)
         )
        if not response.ok:
            raise APIFailure

        data = json.loads(response.text)

        if len(data[library_name]) == 0:
            raise NoResults

        short_results_df  = pd.DataFrame(data[library_name])
        all_terms_list = []
        all_pvalues_list = []
        all_adjusted_pvalues_list = []

        all_terms = []
        all_pvalues = [] 
        all_adjusted_pvalues = []

        for value in short_results_df.itertuples():
            if value[3] < 0.05:
                all_terms_list.append(value[2])
                all_pvalues_list.append(value[3])
                all_adjusted_pvalues_list.append(value[7])

        all_terms.append(all_terms_list)
        all_pvalues.append(all_pvalues_list)
        all_adjusted_pvalues.append(all_adjusted_pvalues_list)
        
        results_df  = pd.DataFrame(data[library_name])
        # adds library name to the data frame so the libraries can be distinguished
        results_df['library'] = library_name.replace('_', '')

    return [results_df, short_results_df, all_terms, all_pvalues, all_adjusted_pvalues, str(short_id)]




# Enrichr API Function for Manhattan Plot and Bar Chart
# Takes a gene list and Enrichr libraries as input
# Finds top n significantlty enriched pathways
def Enrichr_API_top_n(enrichr_gene_list, all_libraries, threshold_pathways):

    all_terms = []
    all_pvalues =[] 
    all_adjusted_pvalues = []

    for library_name in all_libraries : 
        ENRICHR_URL = 'https://maayanlab.cloud/Enrichr/addList'
        genes_str = '\n'.join(enrichr_gene_list)
        description = ''
        payload = {
            'list': (None, genes_str),
            'description': (None, description)
        }

        response = requests.post(ENRICHR_URL, files=payload)
        if not response.ok:
            raise APIFailure

        data = json.loads(response.text)
        time.sleep(0.5)
        ENRICHR_URL = 'https://maayanlab.cloud/Enrichr/enrich'
        query_string = '?userListId=%s&backgroundType=%s'
        user_list_id = data['userListId']
        short_id = data["shortId"]
        gene_set_library = library_name
        response = requests.get(
            ENRICHR_URL + query_string % (user_list_id, gene_set_library)
         )
        if not response.ok:
            raise APIFailure

        data = json.loads(response.text)

        if len(data[library_name]) == 0:
            raise NoResults

        short_results_df  = pd.DataFrame(data[library_name][0:threshold_pathways])
        all_terms_list = []
        all_pvalues_list = []
        all_adjusted_pvalues_list = []

        all_terms = []
        all_pvalues = [] 
        all_adjusted_pvalues = []

        for value in short_results_df.itertuples():
            if value[3] < 0.05:
                all_terms_list.append(value[2])
                all_pvalues_list.append(value[3])
                all_adjusted_pvalues_list.append(value[7])

        all_terms.append(all_terms_list)
        all_pvalues.append(all_pvalues_list)
        all_adjusted_pvalues.append(all_adjusted_pvalues_list)
        
        results_df  = pd.DataFrame(data[library_name])
        # adds library name to the data frame so the libraries can be distinguished
        results_df['library'] = library_name.replace('_', '')

    return [results_df, short_results_df, all_terms, all_pvalues, all_adjusted_pvalues, str(short_id)]



# Bar Chart Functions
# Takes all terms, all p-values, all adjusted p-values, plot title, Enrichr libraries, and specified figure format
# Displays ALL significantly enriched pathways
def enrichr_figure(all_terms, all_pvalues, all_adjusted_pvalues, plot_name, all_libraries, bar_color, scope, x_param, y_param): 
    # Bar colors
    if bar_color != 'lightgrey':
        bar_color_not_sig = 'lightgrey'
        edgecolor=None
        linewidth=0
        bar_color_not_sig = 'white'
        edgecolor='black'
        linewidth=1    

    plt.figure(figsize=(x_param, y_param))
    
    i = 0
    bar_colors = [bar_color if (x < 0.05) else bar_color_not_sig for x in all_pvalues[i]]
    fig = sns.barplot(x=np.log10(all_pvalues[i])*-1, y=all_terms[i], palette=bar_colors, edgecolor=edgecolor, linewidth=linewidth)
    fig.axes.get_yaxis().set_visible(False)
    fig.set_title(f"Top {scope} significantly enriched pathways - {all_libraries[i].replace('_', ' ')}", fontsize=26)
    fig.set_xlabel(r'$\mathregular{-log_{10}}$(raw p-value)   (* BH-adjusted p-value < 0.05)', fontsize=25)
    fig.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.tick_params(axis='x', which='major', labelsize=20)
    if max(np.log10(all_pvalues[i])*-1)<1:
        fig.xaxis.set_ticks(np.arange(0, max(np.log10(all_pvalues[i])*-1), 0.1))
    for ii,annot in enumerate(all_terms[i]):
        if all_adjusted_pvalues[i][ii] < 0.05:
            annot = '  *'.join([annot, str(str(np.format_float_scientific(all_pvalues[i][ii], precision=2)))]) 
        else:
            annot = '  '.join([annot, str(str(np.format_float_scientific(all_pvalues[i][ii], precision=2)))])

        title_start= max(fig.axes.get_xlim())/200
        fig.text(title_start, ii, annot, ha='left', wrap = True, fontsize = 26)

    fig.spines['right'].set_visible(False)
    fig.spines['top'].set_visible(False)

    
    plt.savefig(plot_name, bbox_inches = 'tight')
    
    # Show plot 
    plt.show()  


def compute_metrics(predictions, labels):
    predictions_cls = (predictions > 0.5).astype(int)
    accuracy = np.mean(predictions_cls == labels)
    roc_auc = roc_auc_score(labels, predictions)
    precision_recall = precision_recall_curve(labels, predictions)
    pr_auc = auc(precision_recall[1], precision_recall[0])
    return accuracy, roc_auc, pr_auc


def graph_to_matrix(graph):
    genes = list(graph.nodes())
    matrix = np.zeros((len(genes), len(genes)))
    gene_index = {gene: idx for idx, gene in enumerate(genes)}

    for u, v, data in graph.edges(data = True):
        if "weight" in data:
            weight = data["weight"]
        else:
            weight = 1.0 # Default weight if not specified
        matrix[gene_index[u], gene_index[v]] = weight
        matrix[gene_index[v], gene_index[u]] = weight # Assuming undirected graph

    return pd.DataFrame(matrix, index = genes, columns = genes)



def _gene_name(graph, node):
    # Omics graphs exported by igraph store the gene symbol in the 'name' attribute,
    # database/integrated graphs use the gene symbol as node identifier.
    return graph.nodes[node].get('name', node)


def make_folds(valid_genes, n_splits = 5, random_state = 42, fold_file = None):
    valid_genes = sorted(set(valid_genes))
    if fold_file is not None and os.path.exists(fold_file):
        fold_table = pd.read_csv(fold_file)
        in_file = set(fold_table["gene"])
        not_in_file = [gene for gene in valid_genes if gene not in in_file]
        if len(not_in_file) > 0:
            print(f"Warning: {len(not_in_file)} training genes are not in {fold_file} and are left out: {not_in_file}")
        absent = sorted(in_file - set(valid_genes))
        if len(absent) > 0:
            print(f"Warning: {len(absent)} genes of {fold_file} are absent from this network: {absent}")
        valid_genes = [gene for gene in valid_genes if gene in in_file]
        gene_to_fold = dict(zip(fold_table["gene"], fold_table["fold"]))
        folds = []
        for fold in sorted(fold_table["fold"].unique()):
            test_idx = np.array([i for i, gene in enumerate(valid_genes) if gene_to_fold[gene] == fold])
            train_idx = np.array([i for i, gene in enumerate(valid_genes) if gene_to_fold[gene] != fold])
            folds.append((train_idx, test_idx))
        return valid_genes, folds

    kf = KFold(n_splits = n_splits, shuffle = True, random_state = random_state)  # Ensure reproducibility
    folds = list(kf.split(valid_genes))
    if fold_file is not None:
        rows = []
        for fold_idx, (train_idx, test_idx) in enumerate(folds):
            for i in test_idx:
                rows.append({"gene": valid_genes[i], "fold": fold_idx + 1, "random_state": random_state})
        pd.DataFrame(rows).sort_values(["fold", "gene"]).to_csv(fold_file, sep = ",", index = False)
        print(f"Fold assignments saved to {fold_file}")
    return valid_genes, folds


def common_valid_genes(graphs, genes):
    common = set(genes)
    for graph in graphs:
        common = common & set(_gene_name(graph, node) for node in graph.nodes())
    return sorted(common)


def common_universe(graphs):
    universe = None
    for graph in graphs:
        names = set(_gene_name(graph, node) for node in graph.nodes())
        universe = names if universe is None else universe & names
    return universe


def map_genes_to_graph(genes, graph, aliases_file = "../PubmedSearch/Aliases.csv", previous_symbols = None):
    previous_symbols = {} if previous_symbols is None else previous_symbols
    nodes = set(_gene_name(graph, node) for node in graph.nodes())
    aliases = pd.read_csv(aliases_file)
    alias_dict = {}
    reverse_alias = {}
    for gene, alias_list in zip(aliases["genes"], aliases["aliases"]):
        try:
            alias_list = ast_literal(alias_list)
        except (ValueError, SyntaxError):
            alias_list = []
        alias_dict[str(gene)] = alias_list
        for alias in alias_list:
            reverse_alias.setdefault(alias, set()).add(str(gene))

    mapped = []
    rows = []
    for gene in genes:
        if gene in nodes:
            mapped.append(gene)
            rows.append({"input_gene": gene, "gene_in_graph": gene, "rule": "same symbol"})
            continue
        if previous_symbols.get(gene) in nodes and previous_symbols[gene] not in mapped:
            mapped.append(previous_symbols[gene])
            rows.append({"input_gene": gene, "gene_in_graph": previous_symbols[gene], "rule": "HGNC previous symbol"})
            continue
        hits = [alias for alias in alias_dict.get(gene, []) if alias in nodes]
        if len(hits) == 0:
            hits = [other for other in reverse_alias.get(gene, set()) if other in nodes]
        if len(hits) == 1 and hits[0] not in mapped:
            mapped.append(hits[0])
            rows.append({"input_gene": gene, "gene_in_graph": hits[0], "rule": "alias"})
        elif len(hits) > 1:
            rows.append({"input_gene": gene, "gene_in_graph": None, "rule": f"ambiguous alias {hits}"})
        else:
            rows.append({"input_gene": gene, "gene_in_graph": None, "rule": "absent from the graph"})
    return mapped, pd.DataFrame(rows)


def ast_literal(value):
    # Aliases.csv stores python lists as strings
    import ast
    if isinstance(value, str) and value.startswith("["):
        return ast.literal_eval(value)
    return []


def nested_cv_pagerank(graphs, genes, damping_factors = None, n_splits = 5, n_inner_splits = 5,
                       random_state = 42, k = 100, universe = None, out_dir = None, fold_file = None):
    if damping_factors is None:
        damping_factors = np.round(np.arange(0.1, 1, 0.1), 1)
    valid_genes = common_valid_genes(graphs.values(), genes)
    if fold_file is None:
        fold_file = None if out_dir is None else f"{out_dir}/outer_folds_random_state_{random_state}.csv"
    valid_genes, outer_folds = make_folds(valid_genes, n_splits, random_state, fold_file)

    outer_results = []
    inner_rows = []
    for outer_idx, (train_idx, test_idx) in enumerate(outer_folds):
        outer_train_genes = [valid_genes[i] for i in train_idx]
        outer_test_genes = [valid_genes[i] for i in test_idx]
        inner_genes, inner_folds = make_folds(outer_train_genes, n_inner_splits, random_state + outer_idx + 1)

        # Inner loop: choose the network and the damping factor
        best = None
        for name, graph in graphs.items():
            first_node = next(iter(graph.nodes))
            run = run_page_rank_omics if 'name' in graph.nodes[first_node] else run_page_rank_databases
            for df in tqdm(damping_factors, desc = f"Outer fold {outer_idx + 1} - inner CV on {name}"):
                evaluations = run(df, graph, inner_folds, inner_genes, k, universe)
                inner_auc = np.mean([e["auc_roc"] for e in evaluations])
                inner_rows.append({"outer_fold": outer_idx + 1, "network": name,
                                   "damping_factor": df, "inner_auc_roc": inner_auc})
                if best is None or inner_auc > best[2]:
                    best = (name, df, inner_auc)

        # Outer evaluation of the selected model (training genes of the outer fold as seeds)
        name, df, inner_auc = best
        graph = graphs[name]
        first_node = next(iter(graph.nodes))
        run = run_page_rank_omics if 'name' in graph.nodes[first_node] else run_page_rank_databases
        evaluation = run(df, graph, [(train_idx, test_idx)], valid_genes, k, universe)[0]
        evaluation["fold"] = outer_idx + 1
        outer_results.append({**evaluation, "selected_network": name, "selected_damping_factor": df,
                              "inner_auc_roc": inner_auc, "test_genes": ";".join(outer_test_genes),
                              "random_state": random_state})
        print(f"Outer fold {outer_idx + 1}: selected {name} with damping factor {df} "
              f"(inner AUC {inner_auc:.3f}) -> outer AUC {evaluation['auc_roc']:.3f}")

    outer_results = pd.DataFrame(outer_results)
    if out_dir is not None:
        outer_results.to_csv(f"{out_dir}/nested_cv_outer_folds_random_state_{random_state}.csv", sep = ",", index = False)
        pd.DataFrame(inner_rows).to_csv(f"{out_dir}/nested_cv_inner_results_random_state_{random_state}.csv", sep = ",", index = False)
    print(f"Nested CV AUC: {outer_results['auc_roc'].mean():.3f} ± {outer_results['auc_roc'].std():.3f} (mean ± SD over outer folds)")
    return outer_results


def paired_comparison(results_a, results_b, metric = "auc_roc", n_splits = 5):
    keys = ["random_state", "fold"] if ("random_state" in results_a and "random_state" in results_b) else ["fold"]
    # Check that the comparison is really paired: when both tables list their held-out genes, they must be the same
    if "test_genes" in results_a and "test_genes" in results_b:
        check = results_a[keys + ["test_genes"]].merge(results_b[keys + ["test_genes"]], on = keys, suffixes = ("_a", "_b"))
        same = [set(a.split(";")) == set(b.split(";")) for a, b in zip(check["test_genes_a"], check["test_genes_b"])]
        if not all(same):
            print(f"Warning: the held-out genes differ in {len(same) - sum(same)} of {len(same)} folds: "
                  "the two methods were not evaluated on the same folds, so this comparison is NOT paired.")
    merged = results_a[keys + [metric]].merge(results_b[keys + [metric]], on = keys, suffixes = ("_a", "_b"))
    diff = (merged[f"{metric}_a"] - merged[f"{metric}_b"]).to_numpy()
    J = len(diff)
    mean_diff = diff.mean()
    # n_test / n_train = 1 / (n_splits - 1) in k-fold CV
    se = np.sqrt((1 / J + 1 / (n_splits - 1)) * diff.var(ddof = 1)) if J > 1 else np.nan
    t_crit = stats.t.ppf(0.975, J - 1) if J > 1 else np.nan
    p_t = 2 * stats.t.sf(abs(mean_diff / se), J - 1) if (J > 1 and se > 0) else np.nan
    p_w = stats.wilcoxon(diff).pvalue if (J > 1 and np.any(diff != 0)) else np.nan
    return {"metric": metric, "n_folds": J, "mean_a": merged[f"{metric}_a"].mean(),
            "mean_b": merged[f"{metric}_b"].mean(), "mean_difference": mean_diff,
            "ci95_low": mean_diff - t_crit * se, "ci95_high": mean_diff + t_crit * se,
            "p_corrected_t_test": p_t, "p_wilcoxon": p_w,
            "n_folds_a_better": int((diff > 0).sum()), "n_folds_b_better": int((diff < 0).sum())}


def run_baseline(method, graph, folds, valid_genes, k = 100, universe = None, df = 0.85):
    fold_evaluations = []
    names = {node: _gene_name(graph, node) for node in graph.nodes()}
    if method == "degree":
        global_scores = {names[node]: d for node, d in graph.degree(weight = "weight")}
    elif method == "pagerank":
        global_scores = {names[node]: s for node, s in nx.pagerank(graph, alpha = df, weight = "weight").items()}
    for fold_idx, (train_idx, test_idx) in enumerate(folds):
        train_genes = [valid_genes[i] for i in train_idx]
        test_genes = [valid_genes[i] for i in test_idx]
        if method == "neighbour":
            train_set = set(train_genes)
            scores = {}
            for node in graph.nodes():
                scores[names[node]] = sum(data.get("weight", 1.0) for neighbour, data in graph[node].items()
                                          if names[neighbour] in train_set)
        else:
            scores = global_scores
        scores_filtered = {gene: score for gene, score in scores.items()
                           if gene not in train_genes and (universe is None or gene in universe)}
        evaluation = evaluate_fold(test_genes, scores_filtered, k = k)
        fold_evaluations.append({"fold": fold_idx + 1, "method": method, **evaluation, "test_genes": ";".join(test_genes)})
    return fold_evaluations


def ppr_scores_matrix(graph, seed_sets, df, tol = 1.0e-6, max_iter = 100, weight = "weight"):
    nodelist = list(graph.nodes())
    names = [_gene_name(graph, node) for node in nodelist]
    index = {name: i for i, name in enumerate(names)}
    N = len(nodelist)
    A = nx.to_scipy_sparse_array(graph, nodelist = nodelist, weight = weight, dtype = float)
    S = np.asarray(A.sum(axis = 1)).ravel()
    Q = np.zeros(N)
    Q[S != 0] = 1.0 / S[S != 0]
    A = sp.csr_array(sp.diags(Q) @ A)
    AT = A.T.tocsr()
    is_dangling = S == 0
    P = np.zeros((N, len(seed_sets)))
    for j, seeds in enumerate(seed_sets):
        idx = [index[gene] for gene in seeds if gene in index]
        P[idx, j] = 1.0 / len(idx)
    X = np.full((N, len(seed_sets)), 1.0 / N)
    for _ in range(max_iter):
        X_last = X
        X = df * (AT @ X + P * X[is_dangling].sum(axis = 0)) + (1 - df) * P
        if np.abs(X - X_last).sum(axis = 0).max() < N * tol:
            return names, X
    raise nx.PowerIterationFailedConvergence(max_iter)


def benjamini_hochberg(p_values):
    p_values = np.asarray(p_values, dtype = float)
    n = len(p_values)
    order = np.argsort(p_values)
    q = p_values[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q_values = np.empty(n)
    q_values[order] = np.minimum(q, 1)
    return q_values


def empirical_pvalues(df, graph, valid_genes, n_permutations = 10000, n_bins = 10, random_state = 42, batch = 100):
    rng = np.random.default_rng(random_state)
    names, real = ppr_scores_matrix(graph, [valid_genes], df)
    real = real[:, 0]
    strength = dict(graph.degree(weight = "weight"))
    strength = np.array([strength[node] for node in graph.nodes()])
    names = np.array(names)
    is_seed = np.isin(names, valid_genes)
    bins = pd.qcut(np.log1p(strength), q = n_bins, labels = False, duplicates = "drop")
    seed_bins = pd.Series(bins[is_seed]).value_counts()

    count_ge = np.zeros(len(names))
    null_sum = np.zeros(len(names))
    for start in tqdm(range(0, n_permutations, batch), desc = "Degree-matched randomisations"):
        seed_sets = []
        for _ in range(min(batch, n_permutations - start)):
            random_genes = []
            for b, n in seed_bins.items():
                pool = names[(bins == b) & ~is_seed]
                random_genes.extend(rng.choice(pool, size = n, replace = False))
            seed_sets.append(random_genes)
        _, null = ppr_scores_matrix(graph, seed_sets, df)
        count_ge += (null >= real[:, None]).sum(axis = 1)
        null_sum += null.sum(axis = 1)

    results = pd.DataFrame({"Gene": names, "Score": real, "Weighted_degree": strength,
                            "Mean_random_score": null_sum / n_permutations,
                            "Empirical_p": (1 + count_ge) / (1 + n_permutations)})
    results = results[~is_seed].copy()
    results["BH_q"] = benjamini_hochberg(results["Empirical_p"])
    results = results.sort_values(by = "Score", ascending = False).reset_index(drop = True)
    results["Rank"] = results.index + 1
    return results


def seed_subset_stability(df, graph, valid_genes, top_n = 49, n_subsets = 100, fraction = 0.8, random_state = 42):
    rng = np.random.default_rng(random_state)
    subsets = [list(rng.choice(valid_genes, size = int(round(fraction * len(valid_genes))), replace = False))
               for _ in range(n_subsets)]
    names, scores = ppr_scores_matrix(graph, [valid_genes] + subsets, df)
    names = np.array(names)
    candidates = ~np.isin(names, valid_genes)

    def top(column):
        s = scores[:, column].copy()
        s[~candidates] = -np.inf
        return set(names[np.argsort(-s, kind = "stable")[:top_n]])

    reference = top(0)
    jaccards = []
    frequency = {}
    for j in range(1, n_subsets + 1):
        top_j = top(j)
        jaccards.append(len(top_j & reference) / len(top_j | reference))
        for gene in top_j:
            frequency[gene] = frequency.get(gene, 0) + 1
    frequency = pd.DataFrame({"Gene": list(frequency.keys()),
                              "Frequency_in_top": np.array(list(frequency.values())) / n_subsets})
    frequency["In_reference_top"] = frequency["Gene"].isin(reference)
    return pd.DataFrame({"subset": range(1, n_subsets + 1), "jaccard_vs_all_genes": jaccards}), \
        frequency.sort_values(by = "Frequency_in_top", ascending = False).reset_index(drop = True)


def heldout_recovery(ranked_genes, train_genes, test_genes, ks = (10, 20, 49, 100)):
    ranked_genes = [gene for gene in ranked_genes if gene not in set(train_genes)]
    rows = []
    for k in ks:
        hits = len(set(ranked_genes[:k]) & set(test_genes))
        rows.append({"K": k, "hits": hits, "recall_at_K": hits / len(test_genes), "precision_at_K": hits / k,
                     "list_length": len(ranked_genes)})
    return pd.DataFrame(rows)


def nested_cv_classifier(data_graph, training_genes, build_model, param_grid, n_splits = 5, n_inner_splits = 5,
                         n_permutations = 5, random_state = 42, k = 100, out_file = None,
                         fold_file = None, n_configurations = None):
    rng = np.random.default_rng(random_state)
    all_genes = data_graph.index.tolist()
    valid_genes, outer_folds = make_folds([g for g in training_genes if g in set(all_genes)], n_splits, random_state, fold_file)
    configurations = [dict(zip(param_grid.keys(), values)) for values in itertools.product(*param_grid.values())]
    if n_configurations is not None and n_configurations < len(configurations):
        keep = rng.choice(len(configurations), size = n_configurations, replace = False)
        configurations = [configurations[i] for i in sorted(keep)]

    def scores_for(train_genes, params):
        train_set = set(train_genes)
        unlabelled = [gene for gene in all_genes if gene not in train_set]
        total = pd.Series(0.0, index = unlabelled)
        counts = pd.Series(0, index = unlabelled)
        for _ in range(n_permutations):
            negatives = list(rng.choice(unlabelled, size = len(train_genes), replace = False))
            clf = build_model(**params)
            clf.fit(data_graph.loc[train_genes + negatives, :],
                    np.array([1] * len(train_genes) + [0] * len(negatives)))
            prediction = pd.Series(clf.predict_proba(data_graph.loc[unlabelled, :])[:, 1], index = unlabelled)
            out_of_bag = [gene for gene in unlabelled if gene not in set(negatives)]
            total[out_of_bag] += prediction[out_of_bag]
            counts[out_of_bag] += 1
        return (total[counts > 0] / counts[counts > 0]).to_dict()

    rows = []
    for outer_idx, (train_idx, test_idx) in enumerate(outer_folds):
        outer_train = [valid_genes[i] for i in train_idx]
        outer_test = [valid_genes[i] for i in test_idx]
        inner_genes, inner_folds = make_folds(outer_train, n_inner_splits, random_state + outer_idx + 1)
        best = None
        for params in configurations:
            inner_aucs = []
            for inner_train_idx, inner_test_idx in inner_folds:
                inner_train = [inner_genes[i] for i in inner_train_idx]
                inner_test = [inner_genes[i] for i in inner_test_idx]
                inner_aucs.append(evaluate_fold(inner_test, scores_for(inner_train, params), k = k)["auc_roc"])
            if best is None or np.mean(inner_aucs) > best[1]:
                best = (params, np.mean(inner_aucs))
        evaluation = evaluate_fold(outer_test, scores_for(outer_train, best[0]), k = k)
        rows.append({"fold": outer_idx + 1, **evaluation, "selected_parameters": str(best[0]),
                     "inner_auc_roc": best[1], "test_genes": ";".join(outer_test), "random_state": random_state})
        print(f"Outer fold {outer_idx + 1}: selected {best[0]} (inner AUC {best[1]:.3f}) -> outer AUC {evaluation['auc_roc']:.3f}")
    rows = pd.DataFrame(rows)
    if out_file is not None:
        rows.to_csv(out_file, sep = ",", index = False)
    print(f"Nested CV AUC: {rows['auc_roc'].mean():.3f} ± {rows['auc_roc'].std():.3f} (mean ± SD over outer folds)")
    return rows


def Enrichr_API_background(enrichr_gene_list, all_libraries, background, threshold_pathways = None):
    SPEEDRICHR_URL = 'https://maayanlab.cloud/speedrichr/api'
    for library_name in all_libraries:
        response = requests.post(f"{SPEEDRICHR_URL}/addList",
                                 files = {'list': (None, '\n'.join(enrichr_gene_list)), 'description': (None, '')})
        if not response.ok:
            raise RuntimeError("Enrichr (speedrichr) addList failed")
        user_list_id = json.loads(response.text)['userListId']
        time.sleep(0.5)
        response = requests.post(f"{SPEEDRICHR_URL}/addbackground", data = {'background': '\n'.join(background)})
        if not response.ok:
            raise RuntimeError("Enrichr (speedrichr) addbackground failed")
        background_id = json.loads(response.text)['backgroundid']
        time.sleep(0.5)
        response = requests.post(f"{SPEEDRICHR_URL}/backgroundenrich",
                                 data = {'userListId': user_list_id, 'backgroundid': background_id,
                                         'backgroundType': library_name})
        if not response.ok:
            raise RuntimeError("Enrichr (speedrichr) backgroundenrich failed")
        data = json.loads(response.text)

        # Same row format as the /enrich endpoint: [rank, term, p-value, odds ratio, combined score,
        # overlapping genes, adjusted p-value, old p-value, old adjusted p-value]
        results_df = pd.DataFrame(data[library_name])
        go_id = results_df[1].str.extract(r"\((GO:\d+)\)")[0].fillna(results_df[1])
        results_df = results_df[~go_id.duplicated()].reset_index(drop = True)
        short_results_df = results_df if threshold_pathways is None else results_df.iloc[0:threshold_pathways]

        all_terms_list = []
        all_pvalues_list = []
        all_adjusted_pvalues_list = []
        for value in short_results_df.itertuples():
            if value[3] < 0.05:
                all_terms_list.append(value[2])
                all_pvalues_list.append(value[3])
                all_adjusted_pvalues_list.append(value[7])
        all_terms = [all_terms_list]
        all_pvalues = [all_pvalues_list]
        all_adjusted_pvalues = [all_adjusted_pvalues_list]
        results_df['library'] = library_name.replace('_', '')
        print(f"{library_name}: {len(enrichr_gene_list)} input genes, background of {len(background)} genes")

    return [results_df, short_results_df, all_terms, all_pvalues, all_adjusted_pvalues, f"background_{background_id}"]
