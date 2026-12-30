import glob
import networkx as nx
import os
import pandas as pd
import re
import shutil
import sys
import useful_functions 

# Reading the training genes
genes = pd.read_csv("../TrainingGenes/training_genes_stalk_cell.csv")
genes = genes["Feature"].to_list()

# Setting the dataset to process
dataset = sys.argv[1]
if len(sys.argv) != 3:
    sys.exit("Two arguments are required: PPI database and process")

# Setting the process of interest
process = sys.argv[2]
if len(sys.argv) != 3:
    sys.exit("Two arguments are required: PPI database and process")

# Setting the path to the databases folder 
path_data = f"../databases"

# Create a folder for the upcoming threshold benchmark
path_results = f"../results/{process}/{dataset}/Benchmark"
os.makedirs(path_results, exist_ok = True)
   
# Reading the graph file 
G = nx.read_graphml(f"{path_data}/graph_{dataset}.graphml")

# Running a benchmark to determine the best damping factor
benchmark_results = useful_functions.analyse(G, genes)
benchmark_results.to_csv(f"{path_results}/PageRank_evaluation_{dataset}_{process}.csv",
        sep = ",", index = False)

# Retrieving the best DF and saving the file as hyperparameters
hyperparameters_df = benchmark_results[benchmark_results["auc_roc"] == benchmark_results["auc_roc"].max()]
hyperparameters_df.to_csv(f"{path_data}/Hyperparameters_{dataset}_{process}.csv", sep = ",", index = False)
