import os
import useful_functions
from datetime import datetime
import networkx as nx
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold

# String dataset
info_file = "../databases/9606.protein.info.v12.0.txt"
link_file = "../databases/9606.protein.links.v12.0.txt"
string_dir = "../databases"
training_genes_dir = "../TrainingGenes"
fold_file = "../TrainingGenes/fold_assignments.csv"
    
def make_network():
    string_network = pd.read_csv(f"{string_dir}/{link_file}" , sep = " ")
    protein_info = pd.read_csv(f"{string_dir}/{info_file}" , sep = "\t")
    id_to_name = dict(zip(protein_info["#string_protein_id"], protein_info["preferred_name"]))
    # Add gene names to the network data
    string_network["gene1"] = string_network["protein1"].map(id_to_name)
    string_network["gene2"] = string_network["protein2"].map(id_to_name)
    string_network = string_network[string_network['gene1'] != string_network['gene2']]
    # Remove rows where mapping is not possible (e.g., missing gene names)
    string_network = string_network.dropna(subset=["gene1", "gene2"])
    return string_network


def recompute_combined_score(string_network, exclude_channels, prior = 0.041):
    channels = ["neighborhood", "fusion", "cooccurence", "coexpression", "experimental", "database", "textmining"]

    def combine(channels_used):
        one_minus = np.ones(len(string_network))
        for channel in channels_used:
            score = (string_network[channel].to_numpy() / 1000 - prior) / (1 - prior)
            one_minus *= 1 - np.clip(score, 0, None)
        combined = 1 - one_minus
        return np.round(1000 * (combined + prior * (1 - combined)))

    # Check of the re-implementation: all channels should give back (almost) STRING's own combined score
    difference = np.abs(combine(channels) - string_network["combined_score"].to_numpy())
    print(f"Recomputed vs STRING combined score (all channels): median |difference| = {np.median(difference)}")

    string_network = string_network.copy()
    string_network["combined_score"] = combine([c for c in channels if c not in exclude_channels])
    print(f"Combined score recomputed without: {exclude_channels}")
    return string_network


def make_string_graph(string_network , threshold):
    filtered_data = string_network[string_network["combined_score"] > threshold]
    max_score = filtered_data["combined_score"].max()
    filtered_data["normalized_score"] = filtered_data["combined_score"] / max_score
    print(f"shape of filtered data: {filtered_data.shape}")

    string_graph = nx.Graph()  # Directed graph for PageRank
    edges = filtered_data[["gene1", "gene2", "normalized_score"]].values
    string_graph.add_weighted_edges_from(edges)
    return string_graph

def analyse(genes, out_dir, process):
    string_network = make_network()
    thresholds = [0, 100, 200, 300, 400, 500, 600, 700]
    for threshold in thresholds:
        print(f"Processing graph for threshold{threshold}")
        string_graph = make_string_graph(string_network , threshold)
        n_nodes = len(string_graph.nodes())
        n_edges = len(string_graph.edges())
        valid_genes = [node for node in string_graph.nodes(data=False) if node in genes]  # Extract valid genes
        valid_genes, folds = useful_functions.make_folds(valid_genes, n_splits = 5, random_state = 42)

        all_results = []
        k = 100
        for df in np.round(np.arange(0.1,1, 0.1), 1):
            fold_evaluations = useful_functions.run_page_rank_databases(df, string_graph, folds, valid_genes , k)  # Function 
    
            # Collect results for each fold
            for eval_result in fold_evaluations:
                # Add damping factor and fold to the result
                eval_result['damping_factor'] = df
                # Append to the results list
                all_results.append(eval_result)


 
        results_df = pd.DataFrame(all_results)
        average_results_string_per_damping_factor = results_df.groupby("damping_factor").mean()
        average_results_string_per_damping_factor['n_nodes'] = n_nodes
        average_results_string_per_damping_factor['n_edges'] = n_edges
        average_results_string_per_damping_factor['n_tr_genes'] = len(valid_genes)
        average_results_string_per_damping_factor['threshold'] = threshold
        # Reset index for cleaner display
        average_results_string_per_damping_factor = average_results_string_per_damping_factor.reset_index()
    
        
        output_file = f"{out_dir}/page_rank_evaluations_string_graph_{threshold}_{process}.csv"
        average_results_string_per_damping_factor.to_csv(output_file, index=False)
    
    