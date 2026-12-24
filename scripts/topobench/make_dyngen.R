#!/usr/bin/env Rscript
# Formal dyngen generator for phase 1. Run with /home/zhouss/anaconda3/envs/topobench/bin/Rscript.
suppressPackageStartupMessages(library(dyngen))
suppressPackageStartupMessages(library(splatter))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 8) {
  stop('usage: make_dyngen.R topology n_cells n_tfs n_targets n_hks seed sparsity noise outprefix')
}
topology <- args[1]
n_cells <- as.integer(args[2])
n_tfs <- as.integer(args[3])
n_targets <- as.integer(args[4])
n_hks <- as.integer(args[5])
seed <- as.integer(args[6])
sparsity <- as.numeric(args[7])
noise <- as.numeric(args[8])
outprefix <- args[9]
set.seed(seed)

backbone_fun <- switch(topology,
  branch = backbone_bifurcating,
  converge = backbone_bifurcating_converging,
  loop = backbone_bifurcating_cycle,
  linear = backbone_linear,
  stop('unknown topology'))
backbone <- backbone_fun()

# Offline regulatory network: dyngen otherwise downloads a realnet from GitHub.
suppressPackageStartupMessages(library(Matrix))
set.seed(seed + 2024)
n_feat <- n_tfs + n_targets + n_hks
net_n <- max(n_feat + 50, 200)
i <- sample.int(net_n, 800, replace = TRUE)
j <- sample.int(net_n, 800, replace = TRUE)
realnet <- sparseMatrix(i = i, j = j, x = runif(800, 0.1, 1),
                        dims = c(net_n, net_n),
                        dimnames = list(sprintf("g%d", 1:net_n), sprintf("g%d", 1:net_n)))

model <- initialise_model(
  backbone = backbone,
  num_cells = n_cells,
  num_tfs = n_tfs,
  num_targets = n_targets,
  num_hks = n_hks,
  feature_network_params = feature_network_default(realnet = realnet),
    simulation_params = simulation_default(
    total_time = 1000,
    census_interval = 10,
    ssa_algorithm = ssa_etl(tau = 300 / 3600),
    compute_dimred = FALSE,
    compute_rna_velocity = FALSE,
    experiment_params = simulation_type_wild_type(num_simulations = 10)),
  experiment_params = experiment_snapshot(realcount = realnet),
  verbose = FALSE)

out <- generate_dataset(model, format = 'list', make_plots = FALSE,
                        store_dimred = FALSE, store_cellwise_grn = FALSE,
                        store_rna_velocity = FALSE)
dataset <- out$dataset
cnt <- as.matrix(dataset$expression)
# transpose if genes x cells
if (nrow(cnt) != n_cells && ncol(cnt) == n_cells) cnt <- t(cnt)
meta <- dataset$cell_info
model <- out$model
if (!is.null(model$experiment$cell_info)) meta <- model$experiment$cell_info
if (is.null(meta)) meta <- data.frame(cell_id = colnames(cnt))

# Splatter-style nuisance perturbation: library-size thinning + log-normal noise.
set.seed(seed + 10000)
sf <- runif(ncol(cnt), 1 - sparsity, 1)
cnt <- matrix(rpois(length(cnt), pmax(cnt * sf, 0)), nrow = nrow(cnt))
cnt <- round(cnt * exp(rnorm(length(cnt), 0, noise)))
cnt[cnt < 0] <- 0

write.csv(data.frame(cnt), paste0(outprefix, '_counts.csv'), row.names = FALSE)
write.csv(meta, paste0(outprefix, '_meta.csv'), row.names = FALSE)
cat(outprefix, '\n')
