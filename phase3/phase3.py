#!/usr/bin/env python3

"""Phase III: full-data classification with out-of-fold threshold selection.



API references: https://spark.apache.org/docs/4.0.1/ml-classification-regression.html

and https://spark.apache.org/docs/4.0.1/ml-tuning.html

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

from pyspark import StorageLevel

from pyspark.ml import Estimator, Pipeline, PipelineModel

from pyspark.ml.classification import (

    LogisticRegression, DecisionTreeClassifier, RandomForestClassifier,

    GBTClassifier, MultilayerPerceptronClassifier,

)

from pyspark.ml.evaluation import BinaryClassificationEvaluator

from pyspark.ml.feature import (

    Imputer, StringIndexer, OneHotEncoder, VectorAssembler, VectorSlicer,

    StandardScaler, SQLTransformer,

)

from pyspark.ml.functions import vector_to_array

from pyspark.ml.param import Param, Params, TypeConverters

from pyspark.ml.stat import Summarizer

from pyspark.ml.tuning import CrossValidator, ParamGridBuilder

from pyspark.sql import SparkSession, Window, functions as F



SEED = 5644

REVISION = 2

SCORE_BINS = 1000

NUMERICAL = ['distance_miles', 'wx_origin_temp_c', 'wx_origin_wind_speed_ms',

             'wx_origin_visibility_m', 'wx_origin_precip_1h_mm',

             'wx_dest_wind_speed_ms', 'departure_hour']

CATEGORICAL = ['operating_carrier', 'origin_iata', 'dest_iata', 'month', 'day_of_week']

INPUTS = NUMERICAL + CATEGORICAL + ['label', 'flight_date']

BASELINES = {'operating_carrier': 'AA', 'origin_iata': 'ATL', 'dest_iata': 'ATL',

             'month': '8', 'day_of_week': '7'}

MODELS = {'lr': 'Logistic regression', 'dt': 'Decision tree',

          'rf': 'Random forest', 'gbt': 'Gradient-boosted trees', 'mlp': 'Neural network'}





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

        writer.writerows(rows)





def names_of(frame, column):

    attrs = frame.schema[column].metadata['ml_attr']['attrs']

    entries = [item for values in attrs.values() for item in values]

    return [item['name'] for item in sorted(entries, key=lambda item: item['idx'])]





def class_counts(frame):

    counts = {int(row['label']): int(row['count'])

              for row in frame.groupBy('label').count().collect()}

    if set(counts) != {0, 1}:

        raise ValueError('Both classes, encoded 0 and 1, must be present.')

    return counts





def read_raw(spark, phase1, split):

    # Read original input columns, not Phase I's already-fitted feature vectors.

    return (spark.read.parquet(str(phase1 / 'prepared' / split))

            .select(*INPUTS).filter(F.col('label').isin(0.0, 1.0)))





def prepare(spark, phase1, root, folds):

    if (root / 'PREPARE_DONE').exists():

        raise FileExistsError('Preparation already completed; use a new run ID to change it.')

    raw = read_raw(spark, phase1, 'train').persist(StorageLevel.MEMORY_AND_DISK)

    counts = class_counts(raw)

    if min(counts.values()) < folds:

        raise ValueError('Each class needs at least one observation per fold.')

    # Sort within distributed (class, bucket) groups, not one huge window per class.

    # Prefix offsets make round-robin assignment exactly balanced within each class.

    bucketed = (raw.withColumn('_row_id', F.monotonically_increasing_id())

                .withColumn('_bucket', F.pmod(F.xxhash64('_row_id', F.lit(SEED)), F.lit(64)))

                .persist(StorageLevel.MEMORY_AND_DISK))

    bucket_counts = bucketed.groupBy('label', '_bucket').count()

    prefix = Window.partitionBy('label').orderBy('_bucket').rowsBetween(

        Window.unboundedPreceding, -1)

    offsets = bucket_counts.withColumn('_offset', F.coalesce(F.sum('count').over(prefix), F.lit(0)))

    order = Window.partitionBy('label', '_bucket').orderBy(

        F.xxhash64('_row_id', F.lit(SEED + 1)), '_row_id')

    numbered = bucketed.withColumn('_rank', F.row_number().over(order))

    folded = (numbered.join(F.broadcast(offsets.select('label', '_bucket', '_offset')),

                           ['label', '_bucket'])

              .withColumn('_cv_fold', F.pmod(F.col('_rank') - 1 + F.col('_offset'), F.lit(folds)).cast('int'))

              .select(*INPUTS, '_cv_fold'))

    folded.write.mode('overwrite').parquet(str(root / 'prepared/train'))

    bucketed.unpersist()

    raw.unpersist()

    saved = spark.read.parquet(str(root / 'prepared/train'))

    fold_counts = [row.asDict() for row in saved.groupBy('_cv_fold', 'label').count()

                   .orderBy('_cv_fold', 'label').collect()]

    if len(fold_counts) != folds * 2:

        raise ValueError('A fold is missing a class.')

    for label in (0, 1):

        sizes = [row['count'] for row in fold_counts if row['label'] == label]

        if max(sizes) - min(sizes) > 1:

            raise ValueError('Class-stratified fold counts failed verification.')

    write_csv(root / 'tables/cv_fold_counts.csv', fold_counts, ['_cv_fold', 'label', 'count'])

    total = sum(counts.values())

    result = {

        'phase1_results': str(phase1), 'training_rows': total, 'folds': folds,

        'training_class_counts': counts,

        'training_late_percent': 100 * counts[1] / total,

        'majority_class_training_accuracy': max(counts.values()) / total,

        'positive_class': '1 = arrival at least 15 minutes late',

        'predictors': NUMERICAL + CATEGORICAL,

        'fold_assignment': 'Seeded round-robin within each class; no rows sampled or duplicated.',

        'outer_split': 'Phase I chronological split; later test dates excluded from tuning.',

        'preprocessing': 'Imputation, category levels, reference coding, scaling, and class weights fitted within each CV training fold.',

        'selection_metric': 'Unweighted positive-class PR AUC; each selected model refitted on all training rows.',

        'threshold_selection': 'Maximize late-class F1 on pooled out-of-fold predictions; test labels never select thresholds.',

        'revision': REVISION,

    }

    write_json(root / 'preparation.json', result)

    (root / 'PREPARE_DONE').write_text('success\n')

    print(f'Prepared {total:,} training flights in {folds} stratified folds.', flush=True)





class ReferenceSelector(Estimator):

    """Return a native slicer fitted only on this fold's predictors."""

    def _fit(self, dataset):

        names = names_of(dataset, '_candidate')

        variance = np.asarray(dataset.select(

            Summarizer.variance(F.col('_candidate')).alias('v')).first()['v'])

        keep = {i for i, value in enumerate(variance) if value > 1e-12}

        for column in CATEGORICAL:

            prefix = column + '_encoded_'

            group = [i for i in sorted(keep) if names[i].startswith(prefix)]

            if group:

                desired = prefix + BASELINES[column]

                reference = next((i for i in group if names[i] == desired), group[0])

                keep.remove(reference)

        if not keep:

            raise ValueError('No varying predictors in this fold.')

        return VectorSlicer(inputCol='_candidate', outputCol='model_features', indices=sorted(keep))





class ClassWeights(Estimator):

    """Inverse-frequency weights learned inside each CV training fold."""

    def _fit(self, dataset):

        counts = class_counts(dataset)

        n = sum(counts.values())

        w0, w1 = n / (2 * counts[0]), n / (2 * counts[1])

        return SQLTransformer(statement=(

            'SELECT *, CASE WHEN label = 1.0 THEN ' + repr(w1) +

            ' ELSE ' + repr(w0) + ' END AS class_weight FROM __THIS__'))





class AdaptiveMLP(Estimator):

    """Use the fold's encoded input dimension and return a native MLlib model."""

    hiddenUnits = Param(Params._dummy(), 'hiddenUnits', 'Hidden layer width', TypeConverters.toInt)

    maxIter = Param(Params._dummy(), 'maxIter', 'Maximum optimizer iterations', TypeConverters.toInt)



    def __init__(self):

        super().__init__()

        self._setDefault(hiddenUnits=16, maxIter=200)



    def _fit(self, dataset):

        p = dataset.first()['model_features'].size

        return MultilayerPerceptronClassifier(

            featuresCol='model_features', labelCol='label',

            layers=[p, self.getOrDefault(self.hiddenUnits), 2],

            maxIter=self.getOrDefault(self.maxIter), seed=SEED,

            solver='l-bfgs', blockSize=128, tol=1e-5,

        ).fit(dataset)





def build_pipeline(name):

    imputed = [n + '_imputed' for n in NUMERICAL]

    indexed = [n + '_index' for n in CATEGORICAL]

    encoded = [n + '_encoded' for n in CATEGORICAL]

    stages = [

        Imputer(inputCols=NUMERICAL, outputCols=imputed, strategy='median'),

        StringIndexer(inputCols=CATEGORICAL, outputCols=indexed, handleInvalid='keep'),

        OneHotEncoder(inputCols=indexed, outputCols=encoded, dropLast=True, handleInvalid='error'),

    ]

    if name == 'mlp':

        # Center continuous inputs; leave airport/carrier indicators at 0/1.

        # Scaling rare dummies by inverse SD can produce very large activations.

        stages += [

            VectorAssembler(inputCols=imputed, outputCol='_numerical'),

            StandardScaler(inputCol='_numerical', outputCol='_numerical_scaled',

                           withMean=True, withStd=True),

            VectorAssembler(inputCols=['_numerical_scaled'] + encoded, outputCol='_candidate'),

        ]

    else:

        stages.append(VectorAssembler(inputCols=imputed + encoded, outputCol='_candidate'))

    stages.append(ReferenceSelector())

    scaled = name == 'lr'

    if scaled:

        stages.append(StandardScaler(inputCol='model_features', outputCol='features',

                                     withMean=False, withStd=True))

    if name != 'mlp':

        stages.append(ClassWeights())

    common = {'featuresCol': 'features' if scaled else 'model_features', 'labelCol': 'label'}

    if name == 'lr':

        classifier = LogisticRegression(**common, weightCol='class_weight', maxIter=200,

                                        standardization=False, tol=1e-6)

        grid = (ParamGridBuilder().addGrid(classifier.regParam, [0.001, 0.01, 0.1, 1.0])

                .addGrid(classifier.elasticNetParam, [0.0, 1.0]).build())

    elif name == 'dt':

        classifier = DecisionTreeClassifier(**common, weightCol='class_weight', seed=SEED)

        # Depth and minimum leaf size provide pre-pruning. MLlib has no

        # cost-complexity post-pruning API; no post-pruned model is claimed.

        grid = (ParamGridBuilder().addGrid(classifier.maxDepth, [4, 8])

                .addGrid(classifier.minInstancesPerNode, [100, 1000])

                .addGrid(classifier.impurity, ['gini', 'entropy'])

                .addGrid(classifier.maxBins, [32, 64]).build())

    elif name == 'rf':

        classifier = RandomForestClassifier(**common, weightCol='class_weight', seed=SEED,

                                            minInstancesPerNode=100, maxBins=32,

                                            featureSubsetStrategy='sqrt')

        grid = (ParamGridBuilder().addGrid(classifier.numTrees, [20, 50])

                .addGrid(classifier.maxDepth, [4, 8]).build())

    elif name == 'gbt':

        classifier = GBTClassifier(**common, weightCol='class_weight', seed=SEED,

                                   minInstancesPerNode=100, maxBins=32, stepSize=0.1,

                                   featureSubsetStrategy='sqrt')

        grid = (ParamGridBuilder().addGrid(classifier.maxIter, [20, 40])

                .addGrid(classifier.maxDepth, [3, 5]).build())

    else:

        classifier = AdaptiveMLP()

        # One compact hidden layer limits full-data optimization cost.

        grid = ParamGridBuilder().addGrid(classifier.hiddenUnits, [16, 32]).build()

    return Pipeline(stages=stages + [classifier]), classifier, grid





def ratio(a, b):

    return float(a / b) if b else 0.0





def confusion_metrics(tn, fp, fn, tp):

    n = tn + fp + fn + tp

    return {'rows': n, 'TN': tn, 'FP': fp, 'FN': fn, 'TP': tp,

            'accuracy': ratio(tp + tn, n), 'precision': ratio(tp, tp + fp),

            'recall': ratio(tp, tp + fn), 'specificity': ratio(tn, tn + fp),

            'F1': ratio(2 * tp, 2 * tp + fp + fn), 'late_rate': ratio(tp + fn, n),

            'predicted_late_rate': ratio(tp + fp, n)}





def training_diagnostics(model):

    summary = model.summary

    if callable(summary):

        summary = summary()

    history = [float(v) for v in summary.objectiveHistory]

    return {'optimizer_iterations': int(summary.totalIterations),

            'iteration_limit_reached': summary.totalIterations >= model.getMaxIter(),

            'objective_history': history}





def scores(model, raw):

    return (model.transform(raw)

            .select('label', F.col('prediction').cast('int').alias('prediction_default'),

                    vector_to_array('probability')[1].alias('score')))





def validate_scores(frame):

    invalid = frame.filter(F.col('score').isNull() | F.isnan('score') |

                           (F.col('score') < 0) | (F.col('score') > 1)).limit(1).count()

    if invalid:

        raise ValueError('Model produced invalid probability scores.')





def threshold_bucket():

    # Compare to the actual grid boundary to handle floating-point ties.

    lower = F.floor(F.col('score') * SCORE_BINS)

    return (lower + (F.col('score') > lower / F.lit(float(SCORE_BINS))).cast('int')).cast('int')





def threshold_candidates(histogram):

    """Counts for score > threshold, on the grid 0.000, 0.001, ..., 1.000.



    Each bucket is the smallest grid boundary >= score, so a boundary tie is

    negative. Only class/bin counts reach the driver.

    """

    neg, pos = (sum(values[label] for values in histogram.values()) for label in (0, 1))

    if min(neg, pos) <= 0:

        raise ValueError('Threshold validation requires both classes.')

    fp = tp = 0

    rows = []

    for k in range(SCORE_BINS, -1, -1):

        added = histogram.get(k + 1, [0, 0])

        fp += added[0]

        tp += added[1]

        rows.append({'threshold': k / SCORE_BINS,

                     **confusion_metrics(neg - fp, fp, pos - tp, tp)})

    return rows





def select_threshold(fitted, best_index, train, folder):

    chosen = [models[best_index] for models in fitted.subModels]

    # Release the unselected CV models before scoring the validation folds.

    fitted.subModels = None

    histogram = {}

    fold_rows = []

    for fold, model in enumerate(chosen):

        print(f'Scoring threshold-validation fold {fold + 1}/{len(chosen)}...', flush=True)

        held_out = train.filter(F.col('_cv_fold') == fold)

        prediction = scores(model, held_out).persist(StorageLevel.MEMORY_AND_DISK)

        try:

            validate_scores(prediction)

            bins = (prediction.withColumn('_bin', threshold_bucket())

                    .groupBy('_bin', 'label').count().collect())

            fold_n = 0

            for row in bins:

                histogram.setdefault(row['_bin'], [0, 0])[int(row['label'])] += int(row['count'])

                fold_n += int(row['count'])

            row_summary = {'fold': fold, 'validation_rows': fold_n}

            if model.stages[-1].__class__.__name__ in (

                    'LogisticRegressionModel', 'MultilayerPerceptronClassificationModel'):

                info = training_diagnostics(model.stages[-1])

                row_summary.update({k: info[k] for k in ('optimizer_iterations', 'iteration_limit_reached')})

            fold_rows.append(row_summary)

        finally:

            prediction.unpersist()

    table = threshold_candidates(histogram)

    # In a tie, prefer higher precision, then the higher threshold.

    selected = max((row for row in table if 0 < row['threshold'] < 1),

                   key=lambda row: (row['F1'], row['precision'], row['threshold']))

    write_csv(folder / 'threshold_validation.csv', table, list(table[0]))

    result = {'threshold': selected['threshold'],

              'criterion': 'Maximum pooled out-of-fold late-class F1; tie-break precision, then threshold.',

              'decision_rule': 'Predict late when score > threshold.',

              'grid_step': 1 / SCORE_BINS,

              'candidate_threshold_range': [0.001, 0.999],

              'validation_rows': selected['rows'], 'folds': fold_rows,

              'selected_validation_metrics': selected,

              'validation_metrics_at_0_5': next(row for row in table if row['threshold'] == 0.5),

              'evaluation_scope': 'Threshold chosen after PR-AUC hyperparameter selection on the same training folds; selection metrics are not an independent performance estimate.'}

    write_json(folder / 'threshold.json', result)

    return result





def evaluate(model, raw, folder, split, threshold):

    predictions = (model.transform(raw)

                   .select('label', vector_to_array('probability')[1].alias('score'))

                   .withColumn('prediction_default', (F.col('score') > F.lit(0.5)).cast('int'))

                   .withColumn('prediction', (F.col('score') > F.lit(threshold)).cast('int'))

                   .persist(StorageLevel.MEMORY_AND_DISK))

    validate_scores(predictions)

    grouped = predictions.groupBy('label', 'prediction', 'prediction_default').count().collect()

    observed, default_observed = {}, {}

    for row in grouped:

        key = (int(row['label']), int(row['prediction']))

        observed[key] = observed.get(key, 0) + int(row['count'])

        key_default = (int(row['label']), int(row['prediction_default']))

        default_observed[key_default] = default_observed.get(key_default, 0) + int(row['count'])

    evaluator = BinaryClassificationEvaluator(labelCol='label', rawPredictionCol='score', numBins=1000)

    areas = {'ROC_AUC': float(evaluator.evaluate(predictions, {evaluator.metricName: 'areaUnderROC'})),

             'PR_AUC': float(evaluator.evaluate(predictions, {evaluator.metricName: 'areaUnderPR'}))}

    def summarize(counts):

        return {'split': split,

                **confusion_metrics(counts.get((0, 0), 0), counts.get((0, 1), 0),

                                    counts.get((1, 0), 0), counts.get((1, 1), 0)), **areas}

    result, default_result = summarize(observed), summarize(default_observed)

    if split == 'test':

        matrix = [{'actual': a, 'predicted': p, 'count': observed.get((a, p), 0)}

                  for a in (0, 1) for p in (0, 1)]

        write_csv(folder / 'confusion_matrix.csv', matrix, ['actual', 'predicted', 'count'])

        # At most 1,001 aggregated bins reach the driver; every test flight contributes.

        bins = (predictions.withColumn('_bin', F.floor(F.col('score') * 1000).cast('int'))

                .groupBy('_bin', 'label').count().collect())

        hist = {}

        for r in bins:

            hist.setdefault(r['_bin'], [0, 0])[int(r['label'])] += int(r['count'])

        curve = [{'threshold': 1.001, 'FPR': 0.0, 'TPR': 0.0}]

        cum_neg = cum_pos = 0

        for b in sorted(hist, reverse=True):

            cum_neg += hist[b][0]

            cum_pos += hist[b][1]

            curve.append({'threshold': b / 1000,

                          'FPR': ratio(cum_neg, result['TN'] + result['FP']),

                          'TPR': ratio(cum_pos, result['TP'] + result['FN'])})

        write_csv(folder / 'roc_curve.csv', curve, ['threshold', 'FPR', 'TPR'])

    predictions.unpersist()

    return result, default_result





def fit_model(spark, phase1, root, name):

    if not (root / 'PREPARE_DONE').exists():

        raise FileNotFoundError('Run the prepare step first.')

    folder = root / name

    if (folder / 'DONE').exists():

        raise FileExistsError(name + ' already completed; choose a new run ID to rerun.')

    folder.mkdir(parents=True, exist_ok=True)

    preparation = json.loads((root / 'preparation.json').read_text())

    if preparation.get('revision') != REVISION:

        raise ValueError('Use a new run ID and run prepare with this revised script first.')

    train = spark.read.parquet(str(root / 'prepared/train')).persist(StorageLevel.MEMORY_AND_DISK)

    pipeline, classifier, grid = build_pipeline(name)

    evaluator = BinaryClassificationEvaluator(labelCol='label', metricName='areaUnderPR', numBins=1000)

    cv = CrossValidator(estimator=pipeline, estimatorParamMaps=grid, evaluator=evaluator,

                        numFolds=preparation['folds'], foldCol='_cv_fold',

                        parallelism=1, collectSubModels=True, seed=SEED)

    print(f'{MODELS[name]}: {len(grid)} candidates, {preparation["folds"]} folds; full training data.', flush=True)

    start = time.monotonic()

    fitted = cv.fit(train)

    seconds = time.monotonic() - start

    optimization = None

    if name in ('lr', 'mlp'):

        optimization = training_diagnostics(fitted.bestModel.stages[-1])

        write_csv(folder / 'objective_history.csv',

                  [{'iteration': i, 'objective': value}

                   for i, value in enumerate(optimization['objective_history'])],

                  ['iteration', 'objective'])

    index = int(np.argmax(fitted.avgMetrics))

    table = [{'candidate': i + 1,

              'parameters': json.dumps({p.name: clean(v) for p, v in params.items()}, sort_keys=True),

              'mean_validation_PR_AUC': float(fitted.avgMetrics[i]),

              'sd_validation_PR_AUC': float(fitted.stdMetrics[i])}

             for i, params in enumerate(grid)]

    write_csv(folder / 'cv.csv', table, list(table[0]))

    threshold_start = time.monotonic()

    selection = select_threshold(fitted, index, train, folder)

    threshold_seconds = time.monotonic() - threshold_start

    if selection['validation_rows'] != preparation['training_rows']:

        raise ValueError('Out-of-fold threshold selection did not cover every training row exactly once.')

    threshold = selection['threshold']

    # Keep threshold selection in the saved native pipeline as well as its sidecar.

    fitted.bestModel.stages[-1].setThresholds([1 - threshold, threshold])

    # The fitted pipeline contains native MLlib models/transformers only.

    # Save and reload it before evaluation to verify the delivered model is usable.

    fitted.bestModel.write().overwrite().save(str(folder / 'pipeline'))

    best = PipelineModel.load(str(folder / 'pipeline'))

    tuned_train, default_train = evaluate(best, train, folder, 'train', threshold)

    train.unpersist()

    test = read_raw(spark, phase1, 'test')

    tuned_test, default_test = evaluate(best, test, folder, 'test', threshold)

    metrics = [tuned_train, tuned_test]

    write_csv(folder / 'metrics.csv', metrics, list(metrics[0]))

    write_csv(folder / 'metrics_default.csv', [default_train, default_test], list(default_train))

    classifier_model = best.stages[-1]

    details = {p.name: clean(v) for p, v in classifier_model.extractParamMap().items()}

    names = names_of(best.transform(test.limit(1)), 'model_features')

    if name == 'lr':

        write_csv(folder / 'coefficients.csv',

                  [{'feature': n, 'coefficient_on_scaled_input': float(b)}

                   for n, b in zip(names, classifier_model.coefficients.toArray())],

                  ['feature', 'coefficient_on_scaled_input'])

    elif name in ('dt', 'rf', 'gbt'):

        write_csv(folder / 'feature_importance.csv',

                  sorted([{'feature': n, 'importance': float(v)}

                          for n, v in zip(names, classifier_model.featureImportances.toArray())],

                         key=lambda r: -r['importance']), ['feature', 'importance'])

    summary = {'model': MODELS[name], 'code': name, 'revision': REVISION, 'training_rows': metrics[0]['rows'],

               'test_rows': metrics[1]['rows'], 'encoded_predictors': len(names),

               'folds': preparation['folds'], 'grid_candidates': len(grid),

               'fits_including_full_training_refit': len(grid) * preparation['folds'] + 1,

               'CV_seconds_including_refit': round(seconds, 2),

               'threshold_selection_seconds': round(threshold_seconds, 2),

               'best_parameters': {p.name: clean(v) for p, v in grid[index].items()},

               'best_mean_validation_PR_AUC': float(fitted.avgMetrics[index]),

               'threshold': threshold, 'threshold_selection': selection,

               'class_weighting': 'none: MLlib MLP has no weightCol' if name == 'mlp'

                   else 'n / (2 * class count), fitted within each training fold',

               'scaling': ('Continuous predictors centered/scaled; categorical indicators stay 0/1.' if name == 'mlp'

                           else 'All encoded predictors scaled by SD without centering.' if name == 'lr'

                           else 'No scaling required for tree splits.'),

               'decision_rule': 'Predict late when score > the threshold selected on out-of-fold training predictions.',

               'evaluation': 'Unweighted metrics on full splits; positive-class precision, recall, and F1.',

               'ROC': 'MLlib AUC numBins=1000; plotted curve uses 1001 uniform score bins from all test rows.',

               'fitted_parameters': details,

               'train': tuned_train, 'test': tuned_test,

               'default_train': default_train, 'default_test': default_test}

    if name == 'dt':

        summary.update({'depth': classifier_model.depth, 'nodes': classifier_model.numNodes,

                        'pruning': 'Depth and leaf-size limits are pre-pruning. No post-pruning applied.'})

    if name in ('lr', 'mlp'):

        summary['optimizer_iterations'] = optimization['optimizer_iterations']

        summary['iteration_limit_reached'] = optimization['iteration_limit_reached']

        history = optimization['objective_history']

        summary['final_objective'] = history[-1] if history else None

        summary['last_step_relative_objective_change'] = (

            abs(history[-2] - history[-1]) / max(abs(history[-2]), 1e-12) if len(history) > 1 else None)

    write_json(folder / 'summary.json', summary)

    (folder / 'DONE').write_text('success\n')

    print(f'{MODELS[name]} complete: threshold={threshold:.3f}; test PR AUC={tuned_test["PR_AUC"]:.4f}; '

          f'F1={tuned_test["F1"]:.4f} (default={default_test["F1"]:.4f}).', flush=True)





def plots(root):

    import matplotlib

    matplotlib.use('Agg')

    import matplotlib.pyplot as plt

    missing = [code for code in MODELS if not (root / code / 'DONE').exists()]

    if missing:

        raise FileNotFoundError('Complete these model steps before plots: ' + ', '.join(missing))

    figures = root / 'figures'

    figures.mkdir(parents=True, exist_ok=True)

    summaries = [json.loads((root / code / 'summary.json').read_text()) for code in MODELS]

    if any(s.get('revision') != REVISION for s in summaries):

        raise ValueError('These plots require revised model results under a new run ID.')

    comparison = []

    for summary in summaries:

        row = {'model': summary['model'],

               'CV_PR_AUC': summary['best_mean_validation_PR_AUC'],

               **{k: v for k, v in summary['test'].items() if k != 'split'},

               'threshold': summary['threshold'],

               'default_precision': summary['default_test']['precision'],

               'default_recall': summary['default_test']['recall'],

               'default_specificity': summary['default_test']['specificity'],

               'default_F1': summary['default_test']['F1'],

               'class_weights': summary['code'] != 'mlp',

               'CV_seconds': summary['CV_seconds_including_refit'],

               'best_parameters': json.dumps(summary['best_parameters'], sort_keys=True)}

        comparison.append(row)

    write_csv(root / 'tables/classifier_comparison.csv', comparison, list(comparison[0]))

    best_cv = max(summaries, key=lambda s: s['best_mean_validation_PR_AUC'])

    write_json(root / 'comparison.json', {'best_by_training_CV_PR_AUC': best_cv['model'],

               'positive_class': 'Arrival delay >= 15 minutes',

               'false_positive': 'Predict late for a flight that arrives less than 15 minutes late.',

               'false_negative': 'Predict not late for a flight that arrives at least 15 minutes late.'})

    fig, ax = plt.subplots(figsize=(8, 6))

    for summary in summaries:

        with (root / summary['code'] / 'roc_curve.csv').open() as handle:

            points = list(csv.DictReader(handle))

        ax.plot([float(p['FPR']) for p in points], [float(p['TPR']) for p in points],

                label=f'{summary["model"]} (AUC={summary["test"]["ROC_AUC"]:.3f})')

    ax.plot([0, 1], [0, 1], '--', color='gray', label='Random ranking')

    ax.set(xlabel='False positive rate', ylabel='True positive rate (recall)',

           title='Test-set ROC curves', xlim=(0, 1), ylim=(0, 1))

    ax.legend(fontsize=9)

    fig.tight_layout()

    fig.savefig(figures / 'roc_comparison.png', dpi=180)

    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(13, 8))

    for ax, summary in zip(axes.flat, summaries):

        m = summary['test']

        counts = np.array([[m['TN'], m['FP']], [m['FN'], m['TP']]])

        normalized = counts / counts.sum(axis=1, keepdims=True)

        ax.imshow(normalized, vmin=0, vmax=1, cmap='Blues')

        for i in range(2):

            for j in range(2):

                ax.text(j, i, f'{counts[i,j]:,}\n{normalized[i,j]:.1%}', ha='center', va='center',

                        color='white' if normalized[i,j] > .5 else 'black', fontsize=10)

        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=['Not late', 'Late'],

               yticklabels=['Not late', 'Late'], xlabel='Predicted class', ylabel='Actual class',

               title=summary['model'] + f' (threshold={summary["threshold"]:.3f})')

    axes.flat[-1].axis('off')

    fig.suptitle('Test confusion matrices with validation-selected thresholds: counts and row percentages')

    fig.tight_layout()

    fig.savefig(figures / 'confusion_matrices.png', dpi=180)

    plt.close(fig)

    metrics = ['precision', 'recall', 'specificity', 'F1']

    fig, ax = plt.subplots(figsize=(10, 5))

    x = np.arange(len(summaries))

    for i, metric in enumerate(metrics):

        ax.bar(x + (i - 1.5) * .19, [s['test'][metric] for s in summaries], .19, label=metric)

    ax.set(xticks=x, xticklabels=['Logistic', 'Tree', 'Forest', 'GBT', 'MLP'],

           xlabel='Classifier', ylabel='Metric value', ylim=(0, 1),

           title='Test metrics with validation-selected thresholds')

    ax.legend(ncol=4, fontsize=9)

    fig.tight_layout()

    fig.savefig(figures / 'classifier_metrics.png', dpi=180)

    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(x - .18, [s['default_test']['F1'] for s in summaries], .36, label='Default threshold 0.5')

    ax.bar(x + .18, [s['test']['F1'] for s in summaries], .36, label='Out-of-fold selected threshold')

    ax.set(xticks=x, xticklabels=['Logistic', 'Tree', 'Forest', 'GBT', 'MLP'],

           xlabel='Classifier', ylabel='Late-class F1', ylim=(0, 1),

           title='Test F1 before and after threshold selection')

    ax.legend(fontsize=9)

    fig.tight_layout()

    fig.savefig(figures / 'threshold_comparison.png', dpi=180)

    plt.close(fig)

    (figures / 'captions.txt').write_text(

        'roc_comparison.png: Later chronological test flights; no row sample. Curves use up to '

        '1,001 distributed score bins. Legend AUCs use MLlib with numBins=1000.\n'

        'confusion_matrices.png: Full test-set counts; percentages and color are normalized '

        'within actual class. Late means arrival delay >=15 minutes. Thresholds chosen on out-of-fold training predictions.\n'

        'classifier_metrics.png: Full test-set metrics at thresholds selected using out-of-fold training F1. '

        'Precision, recall, and F1 refer to the late class. Four models use class weights; MLP does not.\n'

        'threshold_comparison.png: Full test-set F1 at the default and validation-selected thresholds '

        'for the same fitted model. Threshold changes do not alter ROC or PR AUC.\n')

    print('Comparison table and four figures saved.', flush=True)





def main():

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument('--step', required=True, choices=['prepare', *MODELS, 'plots'])

    parser.add_argument('--phase1', type=Path, required=True)

    parser.add_argument('--output', type=Path, required=True)

    parser.add_argument('--folds', type=int, default=3)

    args = parser.parse_args()

    if args.folds < 2:

        parser.error('--folds must be at least 2')

    args.output.mkdir(parents=True, exist_ok=True)

    if args.step == 'plots':

        plots(args.output)

        return

    spark = (SparkSession.builder.appName('FlightPhase3_' + args.step)

             .config('spark.sql.legacy.parquet.nanosAsLong', 'true')

             .config('spark.sql.session.timeZone', 'UTC').getOrCreate())

    spark.sparkContext.setLogLevel('WARN')

    cores = int(os.environ.get('SLURM_CPUS_PER_TASK', spark.sparkContext.defaultParallelism))

    spark.conf.set('spark.sql.shuffle.partitions', max(8, cores * 4))

    checkpoint = args.output.parent / ('checkpoints_' + os.environ.get('SLURM_JOB_ID', str(os.getpid())))

    spark.sparkContext.setCheckpointDir(str(checkpoint))

    try:

        if not (args.phase1 / 'DIAGNOSTICS_DONE').exists():

            raise FileNotFoundError('Completed Phase I results are required.')

        write_json(args.output / 'runs' / (args.step + '_' + os.environ.get('SLURM_JOB_ID', str(os.getpid())) + '.json'),

                   {'step': args.step, 'job_id': os.environ.get('SLURM_JOB_ID'),

                    'started_utc': datetime.now(timezone.utc).isoformat(), 'spark_version': spark.version,

                    'phase1_results': str(args.phase1), 'cores': cores})

        if args.step == 'prepare':

            prepare(spark, args.phase1, args.output, args.folds)

        else:

            fit_model(spark, args.phase1, args.output, args.step)

    finally:

        spark.stop()





if __name__ == '__main__':

    main()

