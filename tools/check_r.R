scripts <- list.files("src", pattern = "[.]R$", full.names = TRUE, recursive = TRUE)
stopifnot(length(scripts) > 0)
for (script in scripts) parse(file = script)
cat("Parsed", length(scripts), "R scripts\n")
if ("--packages" %in% commandArgs(TRUE)) {
    pkgs <- c("AUCell", "data.table", "Matrix", "SingleCellExperiment", "S4Vectors",
              "muscat", "edgeR", "fgsea", "clusterProfiler", "ggplot2", "sandwich",
              "Seurat", "SingleR", "reticulate", "patchwork", "svglite", "statmod")
    for (pkg in pkgs) {
        version <- tryCatch(as.character(packageVersion(pkg)), error = function(e) "missing")
        cat(pkg, version, "\n")
    }
}
