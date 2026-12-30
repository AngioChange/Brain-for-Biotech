# Importing the required libraries
import glob
import os
import sys
import networkx as nx
import numpy as np
import pandas as pd
import string_analysis
import useful_functions
from tqdm import tqdm

# Reading the training genes
genes = pd.read_csv("../TrainingGenes/training_genes_stalk_cell.csv")
genes = genes["Feature"].to_list()

# Setting the process of interest
process = sys.argv[1]
if len(sys.argv) != 2:
    sys.exit("The process was not specified !")

# Setting the path to the STRING data
path_data = "../databases"

# Setting the path to the STRING graph
path_graph = "../graphs/databases"

# Setting the fold_file argument
fold_file = None

# Create a folder for the upcoming threshold benchmark
path_results = f"../results/{process}/STRING/Benchmark_thresholds"
os.makedirs(path_results, exist_ok = True)

# Reading the network file
string_network = pd.read_csv(f"{path_data}/string_network.csv")
       
# Running a benchmark on the combined_score values to filter the data
# and find the best threshold for gene prioritization
thresholds = [100, 200, 300, 400, 500, 600, 700]
for threshold in tqdm(thresholds, position = 0, desc = "Processing thresholds ..."):
    print(f"Processing graph for threshold {threshold} and process {process}")

    # Initiating the workflow
    string_graph = string_analysis.make_string_graph(string_network, threshold)
    n_nodes = len(string_graph.nodes())
    n_edges = len(string_graph.edges())
    valid_genes = [node for node in string_graph.nodes(data = False) if node in genes]
    valid_genes, folds = useful_functions.make_folds(valid_genes, n_splits = 5, random_state = 42, fold_file = fold_file)

    all_results = []
    k = 100
    for df in np.arange(0.1, 1, 0.1).round(1):
        print("########## Processing damping factor ", df, "##########")
        fold_evaluations = useful_functions.run_page_rank_databases(df, 
            string_graph, 
            folds, 
            valid_genes, 
            k)

        # Retrieving the results for each fold
        for eval_result in fold_evaluations:
            # Add damping factor and fold to the results
            eval_result["damping_factor"] = df
            # Append this to the results list
            all_results.append(eval_result)

    results_df = pd.DataFrame(all_results)
    average_results_string_per_damping_factor = results_df.groupby("damping_factor").mean()
    average_results_string_per_damping_factor["n_nodes"] = n_nodes
    average_results_string_per_damping_factor["n_edges"] = n_edges
    average_results_string_per_damping_factor["n_tr_genes"] = len(valid_genes)
    average_results_string_per_damping_factor["threshold"] = threshold

    # Reset index for a cleaner display
    average_results_string_per_damping_factor = average_results_string_per_damping_factor.reset_index()

    # Saving the results
    average_results_string_per_damping_factor.to_csv(f"{path_results}/pagerank_evaluations_string_graph_{threshold}_{process}.csv",
                                                            sep = ",", index = False)

# Analyzing the benchmark results : we need to determine the best threshold for the scores and the best damping factor
thresholds = []
AUCs = []
Damping_factors = []

files = glob.glob(f"{path_results}/*.csv")
for file in files:
    results = pd.read_csv(file)
    thresholds.append(int(results.loc[:, "threshold"].mean()))

    best_df = results[results["auc_roc"] == results["auc_roc"].max()]
    for i in best_df.itertuples():
        Damping_factors.append(i[1])
        AUCs.append(i[7])

benchmark_process = pd.DataFrame({"Threshold": thresholds,
    "Best_AUC": AUCs,
    "Best_DF": Damping_factors})

benchmark_process.to_csv(f"{path_results}/Benchmark_thresholds_STRING_{process}.csv",
    sep = ",", index = False)

# Using the benchmark to find the hyperparameters (scores threshold and damping factor)
hyperparameters_df = benchmark_process[benchmark_process["Best_AUC"] == benchmark_process["Best_AUC"].max()]
hyperparameters_df.to_csv(f"{path_data}/Hyperparameters_STRING_{process}.csv", sep = ",", index = False)

# Using the best threshold to create a graph file
for i in hyperparameters_df.itertuples():
    best_threshold = i[1]

string_graph = string_analysis.make_string_graph(string_network, best_threshold)
nx.write_graphml(string_graph, f"{path_graph}/graph_STRING_{process}.graphml")