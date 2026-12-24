#!/usr/bin/env python3

"""Phase II regression: OLS inference, lasso path, cross-validation, and figures."""

import argparse

import csv

import json

import math

import os

import time

from datetime import datetime, timezone

from pathlib import Path



import numpy as np

from scipy.stats import f as f_dist, t as t_dist

from pyspark import StorageLevel

from pyspark.ml import Estimator, Pipeline, PipelineModel

from pyspark.ml.evaluation import RegressionEvaluator

from pyspark.ml.feature import Imputer, StringIndexer, OneHotEncoder, VectorAssembler, VectorSlicer

from pyspark.ml.regression import LinearRegression

from pyspark.ml.stat import Summarizer

from pyspark.ml.tuning import CrossValidator, ParamGridBuilder

from pyspark.sql import SparkSession, functions as F



SEED = 5644

TARGET = 'arr_delay_min'

NUMERICAL = ['distance_miles', 'wx_origin_temp_c', 'wx_origin_wind_speed_ms',

             'wx_origin_visibility_m', 'wx_origin_precip_1h_mm',

             'wx_dest_wind_speed_ms', 'departure_hour']

CATEGORICAL = ['operating_carrier', 'origin_iata', 'dest_iata', 'month', 'day_of_week']

# Reference coding matches the observed Phase I removals; no labels choose these.

BASELINES = {'operating_carrier': 'AA', 'origin_iata': 'ATL', 'dest_iata': 'ATL',

             'month': '8', 'day_of_week': '7'}





def serial(value):

    if hasattr(value, 'item'):

        value = value.item()

    if isinstance(value, float) and not math.isfinite(value):

        return None

    if isinstance(value, dict):

        return {str(k): serial(v) for k, v in value.items()}

    if isinstance(value, (list, tuple)):

        return [serial(v) for v in value]

    return value





def write_json(path, value):

    path = Path(path)

    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(json.dumps(serial(value), indent=2, default=str) + '\n')





def write_csv(path, rows, columns):

    path = Path(path)

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open('w', newline='') as handle:

        writer = csv.DictWriter(handle, fieldnames=columns)

        writer.writeheader()

        writer.writerows(rows)





def names_of(frame, column):

    attrs = frame.schema[column].metadata['ml_attr']['attrs']

    entries = [v for group in attrs.values() for v in group]

    return [v['name'] for v in sorted(entries, key=lambda v: v['idx'])]





class ReferenceSelector(Estimator):

    """Fit fold-local reference coding, returning a native, serializable slicer."""

    def _fit(self, dataset):

        names = names_of(dataset, '_candidate')

        variance = np.asarray(dataset.select(Summarizer.variance(F.col('_candidate')).alias('v')).first()['v'])

        keep = {i for i, value in enumerate(variance) if value > 1e-12}

        for original in CATEGORICAL:

            prefix = original + '_encoded_'

            group = [i for i in sorted(keep) if names[i].startswith(prefix)]

            if not group:

                continue

            desired = prefix + BASELINES[original]

            reference = next((i for i in group if names[i] == desired), group[0])

            keep.remove(reference)

        if not keep:

            raise ValueError('No varying predictors remain inside this CV fold.')

        return VectorSlicer(inputCol='_candidate', outputCol='model_features', indices=sorted(keep))





def cv_pipeline():

    imputed = [n + '_imputed' for n in NUMERICAL]

    indexed = [n + '_index' for n in CATEGORICAL]

    encoded = [n + '_encoded' for n in CATEGORICAL]

    lr = LinearRegression(featuresCol='model_features', labelCol=TARGET,

                          elasticNetParam=1.0, standardization=True,

                          fitIntercept=True, maxIter=100, tol=1e-6)

    pipeline = Pipeline(stages=[

        Imputer(inputCols=NUMERICAL, outputCols=imputed, strategy='median'),

        StringIndexer(inputCols=CATEGORICAL, outputCols=indexed, handleInvalid='keep'),

        OneHotEncoder(inputCols=indexed, outputCols=encoded, handleInvalid='error', dropLast=True),

        VectorAssembler(inputCols=imputed + encoded, outputCol='_candidate'),

        ReferenceSelector(), lr,

    ])

    return pipeline, lr





def metrics(model, data, model_name, split, p):

    data = data.drop('prediction')

    summary = model.evaluate(data)

    n = data.count()

    if n <= p + 1:

        raise ValueError('Not enough observations for adjusted R squared.')

    return {'model': model_name, 'split': split, 'rows': n, 'predictor_count': p,

            'R2': float(summary.r2),

            'adjusted_R2': float(1 - (1 - summary.r2) * (n - 1) / (n - p - 1)),

            'MSE': float(summary.meanSquaredError), 'RMSE': float(summary.rootMeanSquaredError)}





def save_prediction_sample(predictions, path, split):

    # Plot only: bounded random sample; all reported metrics use full splits.

    rows = predictions.select('flight_date', TARGET, 'prediction').orderBy(F.rand(SEED)).limit(1000).collect()

    write_csv(path, [{'date': str(r['flight_date']), 'actual': r[TARGET],

                     'predicted': r['prediction'], 'split': split} for r in rows],

              ['date', 'actual', 'predicted', 'split'])





def load_selected(spark, phase1, include_test=True):

    saved = json.loads((phase1 / 'selected_features.json').read_text())

    model = PipelineModel.load(str(phase1 / 'models/feature_selection'))

    frames = []

    for split in (['train', 'test'] if include_test else ['train']):

        raw = spark.read.parquet(str(phase1 / 'prepared' / split))

        raw = raw.filter(F.col(TARGET).isNotNull() & ~F.isnan(TARGET))

        frames.append(model.transform(raw).select('selected_raw', TARGET, 'flight_date')

                      .persist(StorageLevel.MEMORY_AND_DISK))

    return frames[0], (frames[1] if include_test else None), saved['names']





def ols(spark, phase1, root):

    if (root / 'OLS_DONE').exists():

        raise FileExistsError('OLS already completed; use another run ID to rerun.')

    train, test, names = load_selected(spark, phase1)

    p = len(names)

    if p > 4096:

        raise ValueError('Normal-solver coefficient tests require <=4096 features.')

    print('Fitting OLS on all eligible training flights...', flush=True)

    start = time.monotonic()

    model = LinearRegression(featuresCol='selected_raw', labelCol=TARGET, solver='normal',

                             fitIntercept=True, regParam=0.0, elasticNetParam=0.0,

                             standardization=True).fit(train)

    elapsed = time.monotonic() - start

    summary = model.summary

    # These fail explicitly if Spark falls back to a solver without inference.

    errors = np.array(summary.coefficientStandardErrors)

    t_values = np.array(summary.tValues)

    p_values = np.array(summary.pValues)

    if not (np.isfinite(errors).all() and (errors >= 0).all()):

        raise ValueError('Invalid OLS standard errors: check feature rank and solver warnings.')

    n = train.count()

    df_residual = n - p - 1

    if df_residual <= 0:

        raise ValueError('Non-positive residual degrees of freedom.')

    critical = float(t_dist.ppf(.975, df_residual))

    coefficients = np.r_[model.coefficients.toArray(), model.intercept]

    table = []

    for name, beta, se, tv, pv in zip(names + ['Intercept'], coefficients, errors, t_values, p_values):

        table.append({'feature': name, 'coefficient': float(beta), 'standard_error': float(se),

                      't': float(tv), 'p': float(pv), 'significant_0_05': bool(pv < .05),

                      'CI95_lower': float(beta - critical * se), 'CI95_upper': float(beta + critical * se)})

    write_csv(root / 'tables/ols_coefficients.csv', table,

              ['feature', 'coefficient', 'standard_error', 't', 'p', 'significant_0_05', 'CI95_lower', 'CI95_upper'])

    y_mean = float(train.agg(F.avg(TARGET)).first()[0])

    sst = float(train.agg(F.sum((F.col(TARGET) - y_mean) ** 2)).first()[0])

    sse = float(summary.meanSquaredError) * n

    f_stat = max(0.0, (sst - sse) / p) / (sse / df_residual) if sse > 0 else float('inf')

    overall_p = float(f_dist.sf(f_stat, p, df_residual))

    rows = [metrics(model, train, 'OLS', 'train', p), metrics(model, test, 'OLS', 'test', p)]

    write_csv(root / 'tables/ols_metrics.csv', rows, list(rows[0]))

    test_baseline_mse = float(test.agg(F.avg((F.col(TARGET) - y_mean) ** 2)).first()[0])

    result = {'training_rows': n, 'test_rows': rows[1]['rows'], 'predictor_count': p,

              'fit_seconds': round(elapsed, 2), 'train_R2': rows[0]['R2'], 'test_R2': rows[1]['R2'],

              'train_adjusted_R2': rows[0]['adjusted_R2'], 'test_adjusted_R2': rows[1]['adjusted_R2'],

              'test_MSE': rows[1]['MSE'], 'test_RMSE_minutes': rows[1]['RMSE'],

              'training_mean_baseline_test_MSE': test_baseline_mse,

              'significant_predictors_0_05': sum(r['significant_0_05'] for r in table[:-1]),

              'non_significant_predictors_0_05': sum(not r['significant_0_05'] for r in table[:-1]),

              'F_statistic': f_stat, 'F_numerator_df': p, 'F_denominator_df': df_residual,

              'F_p_value': overall_p, 'intercept': float(model.intercept),

              'inference': 'Classical OLS t/F tests and 95% t intervals conditional on this design; '

                           'not cluster-robust. Statistical significance does not imply a large practical effect.',

              'adjusted_R2_definition': '1-(1-R2)*(n-1)/(n-p-1), p is encoded predictor count, excluding intercept.'}

    write_json(root / 'ols_summary.json', result)

    equation = 'Predicted arr_delay_min = ' + format(model.intercept, '.12g')

    equation += ''.join('\n  {:+.12g} * {}'.format(beta, name)

                        for beta, name in zip(model.coefficients.toArray(), names))

    (root / 'ols_equation.txt').write_text(equation + '\n')

    model.write().overwrite().save(str(root / 'models/ols'))

    for split, frame in [('train', train), ('test', test)]:

        save_prediction_sample(model.transform(frame), root / ('tables/ols_plot_' + split + '.csv'), split)

        frame.unpersist()

    (root / 'OLS_DONE').write_text('success\n')

    print(json.dumps(serial(result), indent=2), flush=True)





def lasso(spark, phase1, root, grid, folds):

    if (root / 'LASSO_DONE').exists():

        raise FileExistsError('Lasso already completed; use another run ID to rerun.')

    if folds < 2 or not grid or min(grid) <= 0:

        raise ValueError('Use >=2 folds and strictly positive lambda values.')

    train, _, names = load_selected(spark, phase1, include_test=False)

    # Do not read the held-out test table during parameter selection.

    raw_train = spark.read.parquet(str(phase1 / 'prepared/train')).filter(

        F.col(TARGET).isNotNull() & ~F.isnan(TARGET))

    raw_train = raw_train.select(*(NUMERICAL + CATEGORICAL + [TARGET, 'flight_date']))

    folded = raw_train.withColumn('_cv_fold', F.floor(F.rand(SEED) * folds).cast('int')).persist(StorageLevel.MEMORY_AND_DISK)

    fold_counts = [r.asDict() for r in folded.groupBy('_cv_fold').count().collect()]

    if len(fold_counts) != folds:

        raise ValueError('A CV fold is empty.')

    write_json(root / 'tables/cv_fold_counts.json', fold_counts)

    pipeline, regression = cv_pipeline()

    params = ParamGridBuilder().addGrid(regression.regParam, grid).build()

    cv = CrossValidator(estimator=pipeline, estimatorParamMaps=params,

                        evaluator=RegressionEvaluator(labelCol=TARGET, metricName='rmse'),

                        numFolds=folds, foldCol='_cv_fold', seed=SEED, parallelism=1,

                        collectSubModels=False)

    print('Cross-validation: {} folds x {} lambdas, then a full-training refit.'.format(folds, len(grid)), flush=True)

    start = time.monotonic()

    fitted = cv.fit(folded)

    cv_seconds = time.monotonic() - start

    best = fitted.bestModel

    best_lr = best.stages[-1]

    best_lambda = float(best_lr.getRegParam())

    cv_rows = [{'lambda': float(value), 'mean_validation_RMSE': float(mean),

                'sd_validation_RMSE': float(sd)}

               for value, mean, sd in zip(grid, fitted.avgMetrics, fitted.stdMetrics)]

    write_csv(root / 'tables/lasso_cv.csv', cv_rows,

              ['lambda', 'mean_validation_RMSE', 'sd_validation_RMSE'])

    # Native model stages only: the custom Estimator returns a native VectorSlicer.

    best.write().overwrite().save(str(root / 'models/lasso_pipeline'))

    transformed_train = best.transform(raw_train)

    best_names = names_of(transformed_train, 'model_features')

    # Selected lambda is fixed before evaluating later dates.

    raw_test = spark.read.parquet(str(phase1 / 'prepared/test')).filter(

        F.col(TARGET).isNotNull() & ~F.isnan(TARGET))

    transformed_test = best.transform(raw_test)

    q = len(best_names)

    selected_metrics = [metrics(best_lr, transformed_train, 'CV-selected lasso', 'train', q),

                        metrics(best_lr, transformed_test, 'CV-selected lasso', 'test', q)]

    write_csv(root / 'tables/lasso_metrics.csv', selected_metrics, list(selected_metrics[0]))

    write_csv(root / 'tables/lasso_coefficients.csv', [

        {'feature': name, 'coefficient': float(beta), 'zero': bool(beta == 0.0)}

        for name, beta in zip(best_names, best_lr.coefficients.toArray())

    ], ['feature', 'coefficient', 'zero'])

    save_prediction_sample(transformed_test, root / 'tables/lasso_plot_test.csv', 'test')

    folded.unpersist()



    print('Fitting the lasso coefficient path on the full Phase I-selected training design...', flush=True)

    variance = np.asarray(train.select(Summarizer.variance(F.col('selected_raw')).alias('v')).first()['v'])

    sd = np.sqrt(variance)

    first_zero = {name: None for name in names}

    path_rows, path_summary = [], []

    for lam in [0.0] + sorted(grid):

        model = LinearRegression(featuresCol='selected_raw', labelCol=TARGET, regParam=lam,

                                 elasticNetParam=1.0, standardization=True, fitIntercept=True,

                                 maxIter=100, tol=1e-6).fit(train)

        beta = model.coefficients.toArray()

        zero = beta == 0.0

        for i, name in enumerate(names):

            if zero[i] and first_zero[name] is None:

                first_zero[name] = lam

            path_rows.append({'lambda': lam, 'feature': name, 'coefficient': float(beta[i]),

                              'coefficient_per_training_SD': float(beta[i] * sd[i]), 'zero': bool(zero[i])})

        path_summary.append({'lambda': lam, 'zero_coefficients': int(zero.sum()),

                             'nonzero_coefficients': int((~zero).sum()), 'intercept': float(model.intercept)})

        print('lambda={:g}: {} of {} coefficients zero'.format(lam, int(zero.sum()), len(names)), flush=True)

    write_csv(root / 'tables/lasso_path.csv', path_rows,

              ['lambda', 'feature', 'coefficient', 'coefficient_per_training_SD', 'zero'])

    write_csv(root / 'tables/lasso_path_summary.csv', path_summary,

              ['lambda', 'zero_coefficients', 'nonzero_coefficients', 'intercept'])

    write_csv(root / 'tables/lasso_first_zero.csv', [

        {'feature': name, 'first_zero_on_grid': value} for name, value in sorted(

            first_zero.items(), key=lambda item: (float('inf') if item[1] is None else item[1], item[0]))

    ], ['feature', 'first_zero_on_grid'])

    result = {'folds': folds, 'lambda_grid': grid, 'best_lambda': best_lambda,

              'best_mean_validation_RMSE': min(float(x) for x in fitted.avgMetrics),

              'CV_seconds': round(cv_seconds, 2), 'CV_fits_including_refit': folds * len(grid) + 1,

              'test_R2': selected_metrics[1]['R2'], 'test_MSE': selected_metrics[1]['MSE'],

              'test_RMSE_minutes': selected_metrics[1]['RMSE'],

              'selected_model_dimensions': q,

              'selected_model_nonzero_coefficients': int(np.sum(best_lr.coefficients.toArray() != 0.0)),

              'lambda_at_grid_boundary': best_lambda in [min(grid), max(grid)],

              'cv_preprocessing': 'Medians, category levels, and reference coding refitted within every fold. '

                                  'Reference labels are fixed coding choices; an absent reference uses the first observed level.',

              'path_representation': 'Fixed Phase I-selected design for tracing comparable named coefficients across lambda.',

              'selection_representation_matches_phase1': set(best_names) == set(names),

              'adjusted_R2_note': 'Lasso table uses encoded dimension p for consistency, not an estimated penalized effective degrees of freedom.'}

    write_json(root / 'lasso_summary.json', result)

    train.unpersist()

    (root / 'LASSO_DONE').write_text('success\n')

    print(json.dumps(serial(result), indent=2), flush=True)





def plots(root):

    if not ((root / 'OLS_DONE').exists() or (root / 'LASSO_DONE').exists()):

        raise FileNotFoundError('No completed Phase II model results to plot.')

    import matplotlib

    matplotlib.use('Agg')

    import matplotlib.pyplot as plt

    def read(name):

        with (root / 'tables' / name).open() as handle:

            return list(csv.DictReader(handle))

    dest = root / 'figures'

    dest.mkdir(exist_ok=True)

    if (root / 'OLS_DONE').exists():

        train, test = read('ols_plot_train.csv'), read('ols_plot_test.csv')

        fig, ax = plt.subplots(figsize=(10, 4.5))

        for rows, key, label, color in [(train, 'actual', 'Training actual', 'steelblue'),

                                      (test, 'actual', 'Test actual', 'gray'),

                                      (test, 'predicted', 'Test predicted', 'darkorange')]:

            dates = [datetime.fromisoformat(r['date']) for r in rows]

            ax.scatter(dates, [float(r[key]) for r in rows], s=9, alpha=.45, label=label, color=color)

        ax.set(xlabel='Flight date (scheduled departure in UTC)', ylabel='Arrival delay (minutes)',

               title='OLS actual and predicted flight arrival delays')

        ax.legend()

        fig.autofmt_xdate()

        fig.tight_layout()

        fig.savefig(dest / 'ols_predictions.png', dpi=180)

        plt.close(fig)

    if (root / 'LASSO_DONE').exists():

        cv = read('lasso_cv.csv')

        fig, ax = plt.subplots(figsize=(7, 4))

        ax.errorbar([float(r['lambda']) for r in cv], [float(r['mean_validation_RMSE']) for r in cv],

                    yerr=[float(r['sd_validation_RMSE']) for r in cv], marker='o', capsize=3,

                    label='Mean validation RMSE +/- fold SD')

        ax.set(xscale='log', xlabel='Regularization lambda', ylabel='Validation RMSE (minutes)',

               title='Lasso cross-validation')

        ax.legend()

        fig.tight_layout()

        fig.savefig(dest / 'lasso_cv.png', dpi=180)

        plt.close(fig)

        path = read('lasso_path.csv')

        initial = sorted((r for r in path if float(r['lambda']) == 0),

                         key=lambda r: -abs(float(r['coefficient_per_training_SD'])))[:10]

        fig, ax = plt.subplots(figsize=(10, 6))

        for row in initial:

            values = [r for r in path if r['feature'] == row['feature']]

            ax.plot([float(r['lambda']) for r in values],

                    [float(r['coefficient_per_training_SD']) for r in values],

                    marker='.', label=row['feature'].removesuffix('_imputed'))

        positives = [float(r['lambda']) for r in path if float(r['lambda']) > 0]

        ax.set_xscale('symlog', linthresh=min(positives))

        ax.set(xlabel='Regularization lambda (zero included)', ylabel='Coefficient x training predictor SD (minutes)',

               title='Lasso paths for the 10 largest initial standardized effects')

        ax.legend(fontsize=7, bbox_to_anchor=(1.01, 1), loc='upper left')

        fig.tight_layout()

        fig.savefig(dest / 'lasso_path.png', dpi=180)

        plt.close(fig)

        summary = read('lasso_path_summary.csv')

        fig, ax = plt.subplots(figsize=(7, 4))

        ax.plot([float(r['lambda']) for r in summary], [int(r['nonzero_coefficients']) for r in summary], marker='o')

        ax.set_xscale('symlog', linthresh=min(positives))

        ax.set(xlabel='Regularization lambda (zero included)', ylabel='Nonzero coefficients', title='Lasso feature retention')

        fig.tight_layout()

        fig.savefig(dest / 'lasso_retained_features.png', dpi=180)

        plt.close(fig)

    (dest / 'captions.txt').write_text(

        'OLS predictions: random plotting samples of at most 1,000 training and 1,000 test flights; '

        'all model fits and metrics use full eligible splits. Samples are not performance estimates.\n'

        'Lasso CV: full eligible training data, fold-local preprocessing, RMSE averaged over folds; '

        'error bars show fold standard deviation, not a confidence interval.\n'

        'Lasso path: fixed Phase I-selected design; the figure shows ten initially largest '

        'effects per predictor SD. The CSV includes every predictor. First-zero values refer '

        'only to the tested grid, not exact continuous disappearance thresholds.\n')

    print('Figures saved to ' + str(dest), flush=True)





def main():

    parser = argparse.ArgumentParser()

    parser.add_argument('--step', choices=['ols', 'lasso', 'plots', 'all'], default='ols')

    parser.add_argument('--phase1', required=True)

    parser.add_argument('--output', required=True)

    parser.add_argument('--grid', default='0.01,0.1,1,10')

    parser.add_argument('--folds', type=int, default=3)

    args = parser.parse_args()

    phase1, root = Path(args.phase1).resolve(), Path(args.output).resolve()

    root.mkdir(parents=True, exist_ok=True)

    manifest = {'step': args.step, 'phase1_source': str(phase1), 'job_id': os.getenv('SLURM_JOB_ID'),

                'started_utc': datetime.now(timezone.utc).isoformat(), 'status': 'running'}

    start = time.monotonic()

    spark = None

    try:

        if args.step != 'plots':

            if not (phase1 / 'DIAGNOSTICS_DONE').exists():

                raise FileNotFoundError('Phase I diagnostics are not marked complete at ' + str(phase1))

            spark = (SparkSession.builder.appName('FlightProject-Phase2-' + args.step)

                     .config('spark.sql.session.timeZone', 'UTC')

                     .config('spark.sql.shuffle.partitions', str(max(8, 4 * int(os.getenv('SLURM_CPUS_PER_TASK', '4')))))

                     .getOrCreate())

            spark.sparkContext.setLogLevel('WARN')

            manifest['spark_version'] = spark.version

        if args.step in ['ols', 'all']:

            ols(spark, phase1, root)

        if args.step in ['lasso', 'all']:

            grid = sorted(set(float(v.strip()) for v in args.grid.split(',')))

            lasso(spark, phase1, root, grid, args.folds)

        if args.step in ['plots', 'all']:

            plots(root)

        manifest['status'] = 'success'

    except Exception as exc:

        manifest['status'] = 'failed'

        manifest['error'] = repr(exc)

        raise

    finally:

        manifest['seconds'] = round(time.monotonic() - start, 2)

        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')

        write_json(root / 'runs' / (stamp + '_' + args.step + '.json'), manifest)

        if spark:

            spark.stop()





if __name__ == '__main__':

    main()

