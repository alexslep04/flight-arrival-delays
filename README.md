# Predicting Flight Arrival Delays

This CS 5644 project uses PySpark to study how well flight and weather data predict arrival delays. The models identified broad patterns, but individual flight delays remained difficult to predict precisely.

[Final report](docs/report.pdf) · [Presentation](docs/presentation.pdf)

| Folder | Analysis |
| --- | --- |
| [phase1](phase1/) | Prepare the data, check predictors for multicollinearity, and plot diagnostics. |
| [phase2](phase2/) | Estimate delay in minutes with ordinary least squares and cross-validated lasso regression. |
| [phase3](phase3/) | Compare five classifiers for delays of at least 15 minutes and select decision thresholds using out-of-fold predictions. |
| [phase4](phase4/) | Cluster weather observations with Spark MLlib. |

Each folder pairs the Python code with its Slurm submission script. The original Parquet dataset and generated results are excluded. To reproduce the analysis, adjust the cluster settings and Spark module for your environment, set `FLIGHT_DATA` to the input Parquet file, and run `sbatch submit_phase1.sh all` from `phase1/`. Once it finishes, submit the remaining jobs from their respective folders. Phase 3 runs in stages, starting with `prepare`, followed by the model jobs and then `plots`.
