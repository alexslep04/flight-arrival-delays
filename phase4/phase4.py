#!/usr/bin/env python3

"""Phase IV: full-data weather clustering with native Spark MLlib.



API references: https://spark.apache.org/docs/4.0.1/ml-clustering.html

https://spark.apache.org/docs/4.0.1/api/python/reference/api/pyspark.ml.evaluation.ClusteringEvaluator.html

"""

import argparse

import csv

import json

import math

import os

import time

from datetime import datetime, timezone

from pathlib import Path



import numpy as np

from scipy.optimize import linear_sum_assignment

from pyspark import StorageLevel

from pyspark.ml import Pipeline, PipelineModel

from pyspark.ml.clustering import KMeans, GaussianMixture

from pyspark.ml.evaluation import ClusteringEvaluator

from pyspark.ml.feature import Imputer, StandardScaler, VectorAssembler

from pyspark.ml.functions import vector_to_array

from pyspark.sql import SparkSession, functions as F



SEED = 5644

FEATURES = ['wx_origin_temp_c', 'wx_origin_wind_speed_ms',

            'wx_origin_visibility_m', 'wx_origin_precip_1h_mm']

IMPUTED = [name + '_imputed' for name in FEATURES]

KM_MAX_ITER = 50

GMM_MAX_ITER = 300





def clean(value):

    if hasattr(value, 'item'):

        value = value.item()

    if isinstance(value, float) and not math.isfinite(value):

        return None

    if isinstance(value, dict):

        return {str(k): clean(v) for k, v in value.items()}

    if isinstance(value, (tuple, list)):

        return [clean(v) for v in value]

    return value





def write_json(path, value):

    path = Path(path)

    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(json.dumps(clean(value), indent=2, default=str) + '\n')





def write_csv(path, rows, columns):

    path = Path(path)

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open('w', newline='') as handle:

        writer = csv.DictWriter(handle, fieldnames=columns)

        writer.writeheader()

        writer.writerows(clean(rows))





def alignment_statistics(matrix):

    """Compare partitions using only a small distributed contingency table.



    Cluster IDs are arbitrary. Match GMM IDs to k-means IDs before reporting

    agreement. Adjusted Rand is invariant to that naming and adjusts for chance.

    """

    matrix = np.asarray(matrix, dtype=np.int64)

    n = int(matrix.sum())

    rows, cols = linear_sum_assignment(-matrix)

    mapping = {int(col): int(row) for row, col in zip(rows, cols)}

    agreement = sum(int(matrix[row, col]) for row, col in zip(rows, cols)) / n

    choose2 = lambda count: int(count) * (int(count) - 1) // 2

    pairs = choose2(n)

    index = sum(choose2(v) for v in matrix.flat)

    row_pairs = sum(choose2(v) for v in matrix.sum(axis=1))

    col_pairs = sum(choose2(v) for v in matrix.sum(axis=0))

    expected = row_pairs * col_pairs / pairs if pairs else 0.0

    maximum = (row_pairs + col_pairs) / 2

    ari = (index - expected) / (maximum - expected) if maximum != expected else 1.0

    return mapping, float(agreement), float(ari)





def elbow_suggestion(grid):

    # A complementary heuristic: largest gap below the normalized endpoint line.

    if len(grid) < 3:

        return None

    costs = np.asarray([row['WCSS'] for row in grid], dtype=float)

    if costs[0] <= costs[-1]:

        return None

    x = np.linspace(0, 1, len(costs))

    y = (costs - costs[-1]) / (costs[0] - costs[-1])

    gaps = 1 - x - y

    index = int(np.argmax(gaps))

    return grid[index]['k'] if 0 < index < len(grid) - 1 and gaps[index] > 1e-3 else None





def cluster_profiles(frame, column, model_name, k, total):

    valid_label = F.col('label').isin(0.0, 1.0)

    expressions = [F.count('*').alias('rows'),

                   F.count(F.when(valid_label, 1)).alias('known_delay_labels'),

                   F.sum(F.when(F.col('label') == 1, 1).otherwise(0)).alias('late_flights'),

                   F.avg('arr_delay_min').alias('mean_arrival_delay_minutes')]

    for original, imputed in zip(FEATURES, IMPUTED):

        expressions += [F.avg(imputed).alias(original + '_mean'),

                        (100 * F.avg(F.col(original).isNull().cast('double'))).alias(original + '_missing_percent')]

    observed = {int(r[column]): r.asDict() for r in frame.groupBy(column).agg(*expressions).collect()}

    result = []

    for cluster in range(k):

        row = dict(observed.get(cluster, {}))

        row.pop(column, None)

        row.setdefault('rows', 0)

        row.setdefault('known_delay_labels', 0)

        row.setdefault('late_flights', 0)

        known = row.get('known_delay_labels', 0)

        row.update({'model': model_name, 'cluster': cluster,

                    'percent_of_flights': 100 * row['rows'] / total,

                    'late_percent': 100 * row.get('late_flights', 0) / known if known else None})

        result.append(row)

    return result





def run_clustering(spark, phase1, root, k_min, k_max, selected_k=None):

    source = phase1 / 'prepared/clean'

    raw = spark.read.parquet(str(source)).select(*FEATURES, 'label', 'arr_delay_min')

    for name in FEATURES:

        value = F.col(name).cast('double')

        raw = raw.withColumn(name, F.when(value.isNull() | F.isnan(value) |

                                          (F.abs(value) == float('inf')), None).otherwise(value))

    raw = raw.persist(StorageLevel.MEMORY_AND_DISK)

    audit = raw.agg(F.count('*').alias('rows'),

                    *[F.sum(F.col(c).isNull().cast('long')).alias(c) for c in FEATURES]).first().asDict()

    n = audit.pop('rows')

    if n <= k_max or any(count == n for count in audit.values()):

        raise ValueError('Too few rows, or an entirely missing clustering predictor.')

    phase1_audit = phase1 / 'audit.json'

    if phase1_audit.exists():

        expected = json.loads(phase1_audit.read_text()).get('clean_rows')

        if expected is not None and expected != n:

            raise ValueError('Phase I clean row count does not match the clustering input.')

    preprocessor = Pipeline(stages=[

        Imputer(inputCols=FEATURES, outputCols=IMPUTED, strategy='median'),

        VectorAssembler(inputCols=IMPUTED, outputCol='_weather_raw'),

        StandardScaler(inputCol='_weather_raw', outputCol='features', withMean=True, withStd=True),

    ]).fit(raw)

    scale = preprocessor.stages[-1]

    mean, std = np.asarray(scale.mean), np.asarray(scale.std)

    if not np.isfinite(std).all() or (std <= 0).any():

        raise ValueError('Weather features must have finite, nonzero variation.')

    data = preprocessor.transform(raw).persist(StorageLevel.MEMORY_AND_DISK)

    if data.count() != n:

        raise ValueError('Preprocessing unexpectedly changed the row count.')

    raw.unpersist()

    fit_data = data.select('features')

    evaluator = ClusteringEvaluator(featuresCol='features', predictionCol='km_cluster',

                                     metricName='silhouette', distanceMeasure='squaredEuclidean')

    models, grid = {}, []

    for k in range(k_min, k_max + 1):

        print(f'K-means k={k}: fitting all {n:,} flights...', flush=True)

        started = time.monotonic()

        model = KMeans(k=k, seed=SEED, featuresCol='features', predictionCol='km_cluster',

                       initMode='k-means||', maxIter=KM_MAX_ITER, tol=1e-4).fit(fit_data)

        sizes = [int(v) for v in model.summary.clusterSizes]

        if sum(sizes) != n or sum(size > 0 for size in sizes) < 2:

            raise ValueError(f'K-means k={k} did not produce a valid partition.')

        silhouette = float(evaluator.evaluate(model.transform(fit_data)))

        if not math.isfinite(silhouette):

            raise ValueError('Nonfinite silhouette score.')

        row = {'k': k, 'silhouette': silhouette, 'WCSS': float(model.summary.trainingCost),

               'iterations': int(model.summary.numIter),

               'iteration_limit_reached': model.summary.numIter >= KM_MAX_ITER,

               'minimum_cluster_rows': min(sizes), 'maximum_cluster_rows': max(sizes),

               'fit_and_evaluation_seconds': round(time.monotonic() - started, 2)}

        grid.append(row)

        models[k] = model

        write_csv(root / 'tables/kmeans_grid.csv', grid, list(row))

        print(f'  silhouette={silhouette:.4f}; WCSS={row["WCSS"]:.3f}', flush=True)

    silhouette_k = max(grid, key=lambda row: (row['silhouette'], -row['k']))['k']

    chosen_k = selected_k if selected_k is not None else silhouette_k

    best = models[chosen_k]

    best_row = next(row for row in grid if row['k'] == chosen_k)

    print(f'Gaussian mixture k={chosen_k}: fitting all {n:,} flights...', flush=True)

    started = time.monotonic()

    gmm = GaussianMixture(k=chosen_k, featuresCol='features', predictionCol='gmm_cluster',

                          probabilityCol='gmm_probability', seed=SEED,

                          maxIter=GMM_MAX_ITER, tol=1e-3).fit(fit_data)

    gmm_seconds = time.monotonic() - started

    gmm_iterations = int(gmm.summary.numIter)

    log_likelihood = float(gmm.summary.logLikelihood)

    if not math.isfinite(log_likelihood):

        raise ValueError('Gaussian mixture log-likelihood is nonfinite.')

    weights = [float(v) for v in gmm.weights]

    if not np.isfinite(weights).all() or not np.isclose(sum(weights), 1):

        raise ValueError('Invalid Gaussian mixture weights.')

    # The saved pipeline needs only the four raw weather inputs to make assignments.

    pipeline = PipelineModel(stages=preprocessor.stages + [best, gmm])

    pipeline.write().overwrite().save(str(root / 'models/selected_pipeline'))

    loaded = PipelineModel.load(str(root / 'models/selected_pipeline'))

    assigned = (loaded.stages[-1].transform(loaded.stages[-2].transform(data))

                .withColumn('_prob', vector_to_array('gmm_probability'))

                .withColumn('gmm_max_probability', F.array_max('_prob'))

                .withColumn('gmm_normalized_entropy',

                    F.aggregate('_prob', F.lit(0.0),

                        lambda acc, p: acc - F.when(p > 0, p * F.log(p)).otherwise(F.lit(0.0))) / math.log(chosen_k))

                .persist(StorageLevel.MEMORY_AND_DISK))

    invalid = assigned.filter(

        F.exists('_prob', lambda p: p.isNull() | F.isnan(p) | (p < 0) | (p > 1 + 1e-9)) |

        (F.abs(F.aggregate('_prob', F.lit(0.0), lambda acc, p: acc + p) - 1) > 1e-6)

    ).limit(1).count()

    if invalid:

        raise ValueError('Gaussian mixture generated invalid membership probabilities.')

    pairs = assigned.groupBy('km_cluster', 'gmm_cluster').count().collect()

    contingency = np.zeros((chosen_k, chosen_k), dtype=np.int64)

    for row in pairs:

        contingency[row['km_cluster'], row['gmm_cluster']] = row['count']

    if int(contingency.sum()) != n:

        raise ValueError('Assignment comparison does not cover every input flight.')

    mapping, agreement, ari = alignment_statistics(contingency)

    mapping_expr = F.create_map(*[v for old, new in mapping.items() for v in (F.lit(old), F.lit(new))])

    compared = assigned.withColumn('gmm_aligned_cluster', mapping_expr[F.col('gmm_cluster')])

    compared = compared.withColumn('_agree', F.col('km_cluster') == F.col('gmm_aligned_cluster'))

    overlap = [{'kmeans_cluster': i, 'gmm_component': j, 'gmm_aligned_cluster': mapping[j],

                'rows': int(contingency[i, j])} for i in range(chosen_k) for j in range(chosen_k)]

    write_csv(root / 'tables/assignment_comparison.csv', overlap, list(overlap[0]))

    confidence_by_agreement = [row.asDict() for row in compared.groupBy('_agree').agg(

        F.count('*').alias('rows'), F.avg('gmm_max_probability').alias('mean_max_probability'),

        F.avg('gmm_normalized_entropy').alias('mean_normalized_entropy')).collect()]

    profiles = cluster_profiles(compared, 'km_cluster', 'K-means', chosen_k, n)

    profiles += cluster_profiles(compared, 'gmm_cluster', 'Gaussian mixture', chosen_k, n)

    for row in profiles:

        row['aligned_cluster'] = row['cluster'] if row['model'] == 'K-means' else mapping[row['cluster']]

    columns = ['model', 'cluster', 'aligned_cluster', 'rows', 'percent_of_flights', 'known_delay_labels',

               'late_flights', 'late_percent', 'mean_arrival_delay_minutes']

    columns += [suffix for name in FEATURES for suffix in (name + '_mean', name + '_missing_percent')]

    write_csv(root / 'tables/cluster_profiles.csv', profiles, columns)

    centers = []

    for index, center in enumerate(best.clusterCenters()):

        original = np.asarray(center) * std + mean

        centers.append({'model': 'K-means', 'cluster': index, 'aligned_cluster': index, 'mixture_weight': None,

                        **dict(zip(FEATURES, original))})

    for index, gaussian in enumerate(gmm.gaussiansDF.collect()):

        original = np.asarray(gaussian['mean']) * std + mean

        centers.append({'model': 'Gaussian mixture', 'cluster': index, 'aligned_cluster': mapping[index], 'mixture_weight': weights[index],

                        **dict(zip(FEATURES, original))})

    write_csv(root / 'tables/cluster_centers.csv', centers,

              ['model', 'cluster', 'aligned_cluster', 'mixture_weight'] + FEATURES)

    histogram = [row.asDict() for row in compared.withColumn('bin', F.least(

        F.floor(F.col('gmm_max_probability') * 20).cast('int'), F.lit(19)))

        .groupBy('bin').count().orderBy('bin').collect()]

    write_csv(root / 'tables/gmm_confidence_histogram.csv', histogram, ['bin', 'count'])

    uncertainty = compared.agg(

        F.avg('gmm_max_probability').alias('mean_max_probability'),

        F.avg('gmm_normalized_entropy').alias('mean_normalized_entropy'),

        F.avg((F.col('gmm_max_probability') < 0.8).cast('double')).alias('fraction_below_0_8')

    ).first().asDict()

    uncertainty['max_probability_quantiles_10_50_90'] = compared.approxQuantile(

        'gmm_max_probability', [0.1, 0.5, 0.9], 0.001)

    # Plotting only: every model and every summary above uses all flights.

    sample = compared.select(*IMPUTED, 'km_cluster', 'gmm_cluster', 'gmm_aligned_cluster',

                              'gmm_max_probability').orderBy(F.rand(SEED)).limit(2000).collect()

    write_csv(root / 'tables/plot_sample.csv', [row.asDict() for row in sample],

              IMPUTED + ['km_cluster', 'gmm_cluster', 'gmm_aligned_cluster', 'gmm_max_probability'])

    summary = {

        'rows': n, 'source': str(source), 'features': FEATURES,

        'population': 'All Phase I eligible, deduplicated flights, combining the earlier and later periods.',

        'analysis': 'Independent exploratory clustering; preprocessing and models fitted on this complete population.',

        'target_use': 'Arrival delay and late labels excluded from model inputs and k selection; summarized afterward only.',

        'unit_of_analysis': 'Flight; multiple flights may share the same airport weather observation.',

        'missing_counts': audit,

        'imputation_medians': preprocessor.stages[0].surrogateDF.first().asDict(),

        'scaling': 'Mean centering and division by standard deviation for the four imputed weather predictors.',

        'scaler_mean': mean.tolist(), 'scaler_std': std.tolist(),

        'k_values': list(range(k_min, k_max + 1)), 'selected_k': chosen_k,

        'highest_silhouette_k': silhouette_k, 'wcss_elbow_suggestion': elbow_suggestion(grid),

        'selection_rule': 'User-specified k' if selected_k is not None else 'Highest full-data silhouette; smaller k breaks a tie.',

        'wcss_diagnostic': 'Elbow suggestion is the maximum gap below the normalized endpoint line; inspect WCSS and profiles when justifying k.',

        'kmeans': best_row,

        'gmm': {'k': chosen_k, 'fit_seconds': round(gmm_seconds, 2), 'iterations': gmm_iterations,

                'iteration_limit_reached': gmm_iterations >= GMM_MAX_ITER,

                'log_likelihood': log_likelihood, 'component_weights': weights,

                'occupied_hard_clusters': int(sum(contingency.sum(axis=0) > 0))},

        'assignment_comparison': {'gmm_to_kmeans_mapping': mapping,

                'aligned_agreement_fraction': agreement, 'adjusted_rand_index': ari,

                'confidence_by_agreement': confidence_by_agreement,

                'interpretation': 'Agreement compares two unsupervised partitions; it is not accuracy against known weather classes.'},

        'soft_assignments': uncertainty, 'plot_sample_rows': len(sample),

    }

    write_json(root / 'summary.json', summary)

    assigned.unpersist()

    data.unpersist()

    (root / 'MODELS_DONE').write_text('success\n')

    print(f'Clustering complete: selected k={chosen_k}; aligned agreement={agreement:.3f}; ARI={ari:.3f}.', flush=True)





def read_csv(path):

    with Path(path).open() as handle:

        return list(csv.DictReader(handle))





def plots(root):

    import matplotlib

    matplotlib.use('Agg')

    import matplotlib.pyplot as plt

    if not (root / 'MODELS_DONE').exists():

        raise FileNotFoundError('Clustering must finish before figures can be generated.')

    summary = json.loads((root / 'summary.json').read_text())

    grid = read_csv(root / 'tables/kmeans_grid.csv')

    k = summary['selected_k']

    figures = root / 'figures'

    figures.mkdir(parents=True, exist_ok=True)

    for column, filename, ylabel, title in [

        ('silhouette', 'silhouette_scores.png', 'Silhouette score (squared Euclidean)', 'K-means silhouette analysis'),

        ('WCSS', 'wcss_elbow.png', 'Within-cluster sum of squares', 'K-means WCSS elbow plot'),

    ]:

        fig, ax = plt.subplots(figsize=(8, 5))

        ax.plot([int(row['k']) for row in grid], [float(row[column]) for row in grid], 'o-', label=column)

        ax.axvline(k, color='crimson', linestyle='--', label=f'Selected k={k}')

        if column == 'WCSS' and summary['wcss_elbow_suggestion'] is not None:

            elbow = summary['wcss_elbow_suggestion']

            ax.axvline(elbow, color='gray', linestyle=':', label=f'Elbow heuristic k={elbow}')

        ax.set(xlabel='Number of clusters (k)', ylabel=ylabel, title=title,

               xticks=[int(row['k']) for row in grid])

        ax.legend()

        fig.tight_layout()

        fig.savefig(figures / filename, dpi=180)

        plt.close(fig)

    sample = read_csv(root / 'tables/plot_sample.csv')

    x = [float(row['wx_origin_temp_c_imputed']) for row in sample]

    y = [float(row['wx_origin_visibility_m_imputed']) / 1000 for row in sample]

    palette = plt.get_cmap('tab10')

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)

    for ax, column, title in [(axes[0], 'km_cluster', 'K-means hard assignments'),

                              (axes[1], 'gmm_aligned_cluster', 'GMM: aligned colors, opacity shows confidence')]:

        colors = np.array([palette(int(row[column])) for row in sample])

        colors[:, 3] = .55 if column == 'km_cluster' else np.array(

            [.15 + .85 * float(row['gmm_max_probability']) for row in sample])

        ax.scatter(x, y, c=colors, s=14)

        ax.set(xlabel='Origin temperature (degrees C)', ylabel='Origin visibility (km)', title=title)

        handles = [plt.Line2D([], [], marker='o', linestyle='', color=palette(i),

                             label=f'Cluster {i}') for i in range(k)]

        ax.legend(handles=handles, fontsize=8, ncol=2)

    fig.tight_layout()

    fig.savefig(figures / 'cluster_assignments.png', dpi=180)

    plt.close(fig)

    histogram = {int(row['bin']): int(row['count'])

                 for row in read_csv(root / 'tables/gmm_confidence_histogram.csv')}

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.bar([(i + .5) / 20 for i in range(20)],

           [100 * histogram.get(i, 0) / summary['rows'] for i in range(20)],

           width=.048, label='All eligible flights')

    ax.axvline(.8, color='crimson', linestyle='--', label='Confidence reference 0.8')

    ax.set(xlabel='Largest GMM component membership probability', ylabel='Percentage of flights',

           title='Gaussian mixture assignment confidence', xlim=(0, 1))

    ax.legend()

    fig.tight_layout()

    fig.savefig(figures / 'gmm_confidence.png', dpi=180)

    plt.close(fig)

    (figures / 'captions.txt').write_text(

        'silhouette_scores.png: Squared-Euclidean silhouette evaluated on all eligible flights for k=2 through 8 by default. Higher is better.\n'

        'wcss_elbow.png: Total squared distance to assigned centroids in the four standardized weather dimensions, using all flights. The elbow marker is a geometric heuristic.\n'

        f'cluster_assignments.png: Random plotting sample of {summary["plot_sample_rows"]:,} flights; all models use the complete population. '

        'Only temperature and visibility are displayed; wind and precipitation also enter clustering. Values are median-imputed. '

        'GMM component colors are matched to k-means by maximum overlap; stronger opacity indicates higher membership confidence.\n'

        'gmm_confidence.png: Distribution from all flights, aggregated into 20 probability bins. '

        'The 0.8 line is a descriptive reference. These are model membership probabilities, not verified weather-class probabilities.\n')

    print('Four figures saved.', flush=True)





def main():

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument('--phase1', required=True, type=Path)

    parser.add_argument('--output', required=True, type=Path)

    parser.add_argument('--k-min', default=2, type=int)

    parser.add_argument('--k-max', default=8, type=int)

    parser.add_argument('--selected-k', type=int)

    parser.add_argument('--plots-only', action='store_true')

    args = parser.parse_args()

    if not 2 <= args.k_min < args.k_max:

        parser.error('Use 2 <= k-min < k-max.')

    if args.selected_k is not None and not args.k_min <= args.selected_k <= args.k_max:

        parser.error('selected-k must be inside the evaluated range.')

    root = args.output

    root.mkdir(parents=True, exist_ok=True)

    if (root / 'DONE').exists() and not args.plots_only:

        print('This run already completed. Use a new run ID to change the analysis.', flush=True)

        return

    if not args.plots_only and not (root / 'MODELS_DONE').exists():

        spark = (SparkSession.builder.appName('FlightPhase4')

                 .config('spark.sql.legacy.parquet.nanosAsLong', 'true').getOrCreate())

        spark.sparkContext.setLogLevel('WARN')

        cores = int(os.environ.get('SLURM_CPUS_PER_TASK', spark.sparkContext.defaultParallelism))

        spark.conf.set('spark.sql.shuffle.partitions', max(8, cores * 4))

        write_json(root / 'run.json', {'job_id': os.environ.get('SLURM_JOB_ID'),

                   'node': os.environ.get('SLURMD_NODENAME'), 'cores': cores, 'seed': SEED,

                   'started_utc': datetime.now(timezone.utc).isoformat(), 'spark_version': spark.version,

                   'phase1_results': str(args.phase1)})

        try:

            run_clustering(spark, args.phase1, root, args.k_min, args.k_max, args.selected_k)

        finally:

            spark.stop()

    plots(root)

    (root / 'DONE').write_text('success\n')





if __name__ == '__main__':

    main()

