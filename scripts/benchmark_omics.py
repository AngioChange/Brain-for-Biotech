import glob
import networkx as nx
import os
import pandas as pd
import re
import shutil
import sys
import omics_analysis
from tqdm import tqdm

# Reading the training genes
genes = pd.read_csv("../TrainingGenes/training_genes_stalk_cell.csv")
genes = genes["Feature"].to_list()

# Setting the dataset to process
dataset = sys.argv[1]
if len(sys.argv) != 3:
    sys.exit("Two arguments are required: dataset and process")

# Setting the process of interest
process = sys.argv[2]
if len(sys.argv) != 3:
    sys.exit("Two arguments are required: dataset and process")

# Setting the path to the omics folder 
path_data = f"../graphs/omics/{process_dir}"

# Setting the path to the hyperparameters folder
path_hyperparameters = f"../graphs/omics/hyperparameters/{process}/{dataset}"
if not os.path.exists(f"{path_hyperparameters}"):
    os.mkdir(f"{path_hyperparameters}")

# Listing all the graph files to consider for the input dataset 
files = glob.glob(f"{path_data}/{dataset}*.graphml")

# Create a folder for the upcoming threshold benchmark
path_results = f"../results/{process}/{dataset}/Benchmark_correlation_and_DF"
os.makedirs(path_results, exist_ok = True)

# Initializing the workflow    
for file in tqdm(files, desc = "Processing files ..."):

# Reading the network file and retrieving the correlation threshold that has been applied to generate the graph file
    G = nx.read_graphml(file)
    filename = os.path.basename(file)
    match = re.search(f"{dataset}_(.*)_graph.graphml", filename)

    if match:
        correlation_threshold = match.group(1)
        correlation_threshold = correlation_threshold.replace(".", "")

# Determining the output file name
    output_file = f"{path_results}/benchmark_{dataset}_corr_{correlation_threshold}.csv"

# Running a benchmark on the damping factor value to find the best
    benchmark_results = omics_analysis.analyse(G, genes, correlation_threshold, output_file)    

# Analyzing the benchmark results : we need to determine the best threshold for the scores and the best damping factor
correlation_thresholds = []
AUCs = []
Damping_factors = []

files = glob.glob(f"{path_results}/*.csv")
for file in files:
    results = pd.read_csv(file)
    correlation_thresholds.append(int(results.loc[:, "correlation_threshold"].mean()))

    best_df = results[results["auc_roc"] == results["auc_roc"].max()]
    for i in best_df.itertuples():
        Damping_factors.append(i[1])
        AUCs.append(i[7])

benchmark_process = pd.DataFrame({"correlation_threshold": correlation_thresholds,
    "Best_AUC": AUCs,
    "Best_DF": Damping_factors})

benchmark_process.to_csv(f"{path_results}/Benchmark_damping_factor_{dataset}_{process}.csv",
    sep = ",", index = False)

# Using the benchmark to find the hyperparameters (correlation threshold and damping factor)
hyperparameters_df = benchmark_process[benchmark_process["Best_AUC"] == benchmark_process["Best_AUC"].max()]
hyperparameters_df.to_csv(f"{path_hyperparameters}/Hyperparameters_{dataset}_{process}.csv", sep = ",", index = False)
