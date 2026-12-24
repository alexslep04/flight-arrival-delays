#!/usr/bin/env python3

"""Flight data preparation and Phase I diagnostics."""



import argparse

import csv

import json

import math

import os

import platform

import sys

import time

import traceback

from datetime import datetime, timezone

from pathlib import Path



import numpy as np

from pyspark import StorageLevel

from pyspark.ml import Pipeline

from pyspark.ml.classification import RandomForestClassifier

from pyspark.ml.clustering import KMeans

from pyspark.ml.feature import (

    PCA,

    Imputer,

    OneHotEncoder,

    StandardScaler,

    StringIndexer,

    VectorAssembler,

    VectorSlicer,

)

from pyspark.ml.stat import Correlation, Summarizer

from pyspark.sql import functions as F

from pyspark.sql.types import DoubleType, FloatType, IntegerType, LongType

from scipy.linalg import qr



# Configuration

SEED = 5644

DATA_PATH = str(

    Path.home() / "cs5644/flight_project/data/flights_weather_recent_24mo.parquet"

)

NUMERICAL = [

    "distance_miles",

    "wx_origin_temp_c",

    "wx_origin_wind_speed_ms",

    "wx_origin_visibility_m",

    "wx_origin_precip_1h_mm",

    "wx_dest_wind_speed_ms",

]

CATEGORICAL = ["operating_carrier", "origin_iata", "dest_iata", "month", "day_of_week"]

NUMERICAL_ENGINEERED = NUMERICAL + ["departure_hour"]

REGRESSION_TARGET = "arr_delay_min"

CLASSIFICATION_TARGET = "arr_del15"

TRAIN_FRACTION = 0.8

VIF_LIMIT = 10.0

CLUSTER_FEATURES = [

    "wx_origin_temp_c",

    "wx_origin_wind_speed_ms",

    "wx_origin_visibility_m",

    "wx_origin_precip_1h_mm",

]





# Result helpers

def clean_json(value):

    if hasattr(value, "item"):

        value = value.item()

    if isinstance(value, float) and (not math.isfinite(value)):

        return None

    if isinstance(value, dict):

        return {str(k): clean_json(v) for k, v in value.items()}

    if isinstance(value, (tuple, list)):

        return [clean_json(v) for v in value]

    return value





def save_json(path, data):

    path = Path(path)

    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(json.dumps(clean_json(data), indent=2, default=str) + "\n")





def save_csv(path, rows, columns):

    path = Path(path)

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="") as handle:

        writer = csv.DictWriter(handle, fieldnames=columns)

        writer.writeheader()

        writer.writerows(rows)





def missing_expr(field):

    col = F.col(field.name)

    missing = col.isNull()

    if isinstance(field.dataType, (FloatType, DoubleType)):

        missing = missing | F.isnan(col) | (F.abs(col) == F.lit(float("inf")))

    return missing





def feature_names(df, column):

    attrs = df.schema[column].metadata["ml_attr"]["attrs"]

    entries = [item for values in attrs.values() for item in values]

    return [item["name"] for item in sorted(entries, key=lambda x: x["idx"])]





def progress(text):

    print("\n=== " + text + " ===", flush=True)





# Preprocessing pipeline

def build_pipeline():

    imputed = [name + "_imputed" for name in NUMERICAL_ENGINEERED]

    indexed = [name + "_index" for name in CATEGORICAL]

    encoded = [name + "_encoded" for name in CATEGORICAL]

    return Pipeline(

        stages=[

            Imputer(

                strategy="median", inputCols=NUMERICAL_ENGINEERED, outputCols=imputed

            ),

            StringIndexer(

                inputCols=CATEGORICAL, outputCols=indexed, handleInvalid="keep"

            ),

            OneHotEncoder(

                inputCols=indexed,

                outputCols=encoded,

                dropLast=True,

                handleInvalid="error",

            ),

            VectorAssembler(inputCols=imputed + encoded, outputCol="features_raw"),

            StandardScaler(

                inputCol="features_raw",

                outputCol="features",

                withStd=True,

                withMean=False,

            ),

            VectorAssembler(inputCols=imputed, outputCol="numeric_features"),

            StandardScaler(

                inputCol="numeric_features",

                outputCol="numeric_scaled",

                withStd=True,

                withMean=True,

            ),

        ]

    )





# Data preparation

def prepare(spark, source, root):

    root = Path(root)

    if (root / "PREPARE_DONE").exists():

        raise FileExistsError(

            "Preparation already completed. Use a new run ID to change it."

        )

    progress("Reading original data and counting missing values")

    raw = spark.read.parquet(source)

    required = (

        NUMERICAL

        + CATEGORICAL

        + [

            "sched_dep_local",

            "sched_dep_utc",

            "cancelled",

            "diverted",

            REGRESSION_TARGET,

            CLASSIFICATION_TARGET,

        ]

    )

    absent = sorted(set(required) - set(raw.columns))

    if absent:

        raise ValueError("Required columns missing: " + str(absent))

    expressions = [F.count("*").alias("rows")]

    expressions += [

        F.sum(F.when(missing_expr(f), 1).otherwise(0)).alias("m_" + str(i))

        for i, f in enumerate(raw.schema.fields)

    ]

    audit = raw.agg(*expressions).first().asDict()

    total = int(audit["rows"])

    save_csv(

        root / "tables/missing_original.csv",

        [

            {

                "column": f.name,

                "missing_count": int(audit["m_" + str(i)] or 0),

                "missing_percent": 100 * (audit["m_" + str(i)] or 0) / max(total, 1),

            }

            for i, f in enumerate(raw.schema.fields)

        ],

        ["column", "missing_count", "missing_percent"],

    )

    raw_flags = [

        r.asDict() for r in raw.groupBy("cancelled", "diverted").count().collect()

    ]

    save_json(root / "tables/original_flags.json", raw_flags)

    profile = {

        "source_path": str(Path(source).resolve()),

        "original_rows": total,

        "original_columns": len(raw.columns),

    }

    profile["master_source_path"] = os.getenv("FLIGHT_SOURCE_PATH", DATA_PATH)

    import pyarrow.parquet as pq



    paths = (

        [Path(source)]

        if Path(source).is_file()

        else list(Path(source).rglob("*.parquet"))

    )

    metas = [pq.ParquetFile(path).metadata for path in paths]

    profile["compressed_bytes"] = sum((path.stat().st_size for path in paths))

    profile["uncompressed_parquet_bytes"] = sum(

        (m.row_group(i).total_byte_size for m in metas for i in range(m.num_row_groups))

    )

    progress("Removing exact duplicate source rows and applying eligibility filters")

    unique = raw.dropDuplicates().persist(StorageLevel.MEMORY_AND_DISK)

    n_unique = unique.count()

    profile["exact_duplicates_removed"] = total - n_unique

    flags = unique.filter((F.col("cancelled") == False) & (F.col("diverted") == False))

    profile["eligible_flags_rows"] = flags.count()

    profile["excluded_flags_rows"] = n_unique - profile["eligible_flags_rows"]

    selected = flags.select(*required)

    for name in NUMERICAL + [REGRESSION_TARGET]:

        value = F.col(name).cast("double")

        selected = selected.withColumn(

            name,

            F.when(

                value.isNull() | F.isnan(value) | (F.abs(value) == float("inf")),

                F.lit(None).cast("double"),

            ).otherwise(value),

        )

    selected = selected.withColumn("label", F.col(CLASSIFICATION_TARGET).cast("double"))

    selected = selected.withColumn("flight_date", F.to_date("sched_dep_utc"))

    if isinstance(selected.schema["sched_dep_local"].dataType, (LongType, IntegerType)):

        hour = F.pmod(

            F.floor(F.col("sched_dep_local") / F.lit(3600000000000)), F.lit(24)

        )

    else:

        hour = F.hour("sched_dep_local")

    selected = selected.withColumn("departure_hour", hour.cast("double"))

    for name in CATEGORICAL:

        selected = selected.withColumn(

            name, F.coalesce(F.col(name).cast("string"), F.lit("__MISSING__"))

        )

    profile["rows_missing_both_targets"] = selected.filter(

        F.col("label").isNull() & F.col(REGRESSION_TARGET).isNull()

    ).count()

    selected = selected.filter(

        F.col("label").isNotNull() | F.col(REGRESSION_TARGET).isNotNull()

    )

    profile["rows_missing_scheduled_date"] = selected.filter(

        F.col("flight_date").isNull()

    ).count()

    selected = selected.filter(F.col("flight_date").isNotNull())

    selected.write.mode("overwrite").parquet(str(root / "prepared/clean"))

    unique.unpersist()

    clean = spark.read.parquet(str(root / "prepared/clean")).persist(

        StorageLevel.MEMORY_AND_DISK

    )

    profile["clean_rows"] = clean.count()

    dated = clean.withColumn(

        "_day", F.datediff("flight_date", F.lit("1970-01-01")).cast("double")

    )

    cut = dated.approxQuantile("_day", [TRAIN_FRACTION], 0.001)[0]

    train = dated.filter(F.col("_day") <= cut).drop("_day")

    test = dated.filter(F.col("_day") > cut).drop("_day")

    train_n, test_n = (train.count(), test.count())

    if min(train_n, test_n) < 2:

        raise ValueError("Date split produced too few rows; inspect flight dates.")

    profile.update(

        {

            "train_rows": train_n,

            "test_rows": test_n,

            "split_day_since_epoch": int(cut),

            "split_method": "earlier dates train, later dates test; approximately 80/20",

        }

    )

    missing_train = (

        train.agg(

            *[

                F.sum(F.col(n).isNull().cast("long")).alias(n)

                for n in NUMERICAL_ENGINEERED

            ]

        )

        .first()

        .asDict()

    )

    if any((v == train_n for v in missing_train.values())):

        raise ValueError(

            "An entirely missing training predictor cannot be median-imputed: "

            + str(missing_train)

        )

    progress("Fitting imputation, encoding, and scaling on training rows only")

    model = build_pipeline().fit(train)

    model.write().overwrite().save(str(root / "models/preprocessor"))

    medians = model.stages[0].surrogateDF.first().asDict()

    save_json(root / "tables/training_medians.json", medians)

    profile["imputation"] = {}

    for split, frame in [("train", train), ("test", test)]:

        missing = (

            frame.agg(

                *[

                    F.sum(F.col(n).isNull().cast("long")).alias(n)

                    for n in NUMERICAL_ENGINEERED

                ]

            )

            .first()

            .asDict()

        )

        profile["imputation"][split] = missing

        encoded = model.transform(frame)

        if split == "train":

            names = feature_names(encoded, "features_raw")

            save_json(root / "feature_names.json", names)

            profile["encoded_candidate_dimensions"] = len(names)

        keep = (

            NUMERICAL_ENGINEERED

            + CATEGORICAL

            + [

                REGRESSION_TARGET,

                "label",

                "flight_date",

                "features_raw",

                "features",

                "numeric_features",

                "numeric_scaled",

            ]

        )

        encoded.select(*keep).write.mode("overwrite").parquet(

            str(root / "prepared" / split)

        )

        counts = [r.asDict() for r in frame.groupBy("label").count().collect()]

        known_total = sum((r["count"] for r in counts if r["label"] is not None))

        for row in counts:

            row["percent_of_known"] = (

                100 * row["count"] / known_total

                if row["label"] is not None and known_total

                else None

            )

        save_json(root / ("tables/classes_" + split + ".json"), counts)

        profile[split + "_regression_rows"] = frame.filter(

            F.col(REGRESSION_TARGET).isNotNull()

        ).count()

        profile[split + "_classification_rows"] = known_total

    clean.unpersist()

    profile["candidate_predictors"] = NUMERICAL_ENGINEERED + CATEGORICAL

    profile["target_rule"] = (

        "Existing arr_del15; true means arrival delay >= 15 minutes. Null is not zero."

    )

    profile["excluded_predictors"] = sorted(

        set(raw.columns) - set(profile["candidate_predictors"])

    )

    profile["notes"] = [

        "All observations are used after documented duplicate and eligibility exclusions; no modeling subsample.",

        "Aggregation is used for summaries only. Flights remain the unit of analysis; no downsampling.",

        "Departure hour is derived from the origin-local scheduled clock; month/day_of_week are categorical.",

        "Numerical medians, category levels, and scaling parameters were learned on training only.",

        "StringIndexer reserves unseen categories. Diagnostics removes empty/redundant dummies explicitly.",

        "Target columns remain in saved tables as labels only, never in a feature assembler.",

        "No empirical findings or final feature choices should be reported before inspecting these outputs.",

    ]

    save_json(root / "audit.json", profile)

    (root / "PREPARE_DONE").write_text("success\n")

    progress("Preparation complete: " + str(root))





# Diagnostics

def condition_number(correlation):

    eigenvalues = np.linalg.eigvalsh(correlation)

    if eigenvalues[0] <= 1e-10:

        return float("inf")

    return float(np.sqrt(eigenvalues[-1] / eigenvalues[0]))





def prune_vif(corr, names):

    """Remove exact dependencies first, then remove the worst VIF until <= limit."""

    if len(names) == 1:

        return ([0], [], [{"feature": names[0], "VIF": 1.0}])

    _, r, pivots = qr(corr, pivoting=True, mode="economic")

    rank = int(np.sum(np.abs(np.diag(r)) > 1e-09))

    keep = sorted((int(i) for i in pivots[:rank]))

    history = [

        {

            "feature": names[int(i)],

            "reason": "linear dependency including dummy redundancy",

            "VIF_at_removal": None,

        }

        for i in pivots[rank:]

    ]

    while len(keep) > 1:

        current = corr[np.ix_(keep, keep)]

        vifs = np.diag(np.linalg.inv(current))

        worst = int(np.argmax(vifs))

        if float(vifs[worst]) <= VIF_LIMIT:

            break

        removed = keep.pop(worst)

        history.append(

            {

                "feature": names[removed],

                "reason": "VIF exceeds " + str(VIF_LIMIT),

                "VIF_at_removal": float(vifs[worst]),

            }

        )

    final = np.diag(np.linalg.inv(corr[np.ix_(keep, keep)]))

    return (

        keep,

        history,

        [{"feature": names[i], "VIF": float(v)} for i, v in zip(keep, final)],

    )





def matrix_csv(path, matrix, names):

    save_csv(

        path,

        [

            dict(feature=name, **{n: float(v) for n, v in zip(names, row)})

            for name, row in zip(names, matrix)

        ],

        ["feature"] + names,

    )





def diagnose(spark, root):

    root = Path(root)

    if not (root / "PREPARE_DONE").exists():

        raise FileNotFoundError("Run prepare first with this same run ID.")

    if (root / "DIAGNOSTICS_DONE").exists():

        raise FileExistsError(

            "Diagnostics already completed; use a new run to change choices."

        )

    names = json.loads((root / "feature_names.json").read_text())

    train = spark.read.parquet(str(root / "prepared/train")).persist(

        StorageLevel.MEMORY_AND_DISK

    )

    n_train = train.count()

    result = {

        "training_rows": n_train,

        "methods": ["PCA", "random forest importance", "VIF"],

        "method_scopes": {

            "PCA": "seven imputed numerical predictors including departure hour",

            "random_forest": "all encoded candidate predictors, classification training rows",

            "VIF": "all encoded candidate predictors, all training rows",

        },

    }

    progress("Numerical covariance, correlation, and PCA")

    numeric_stats = train.select(

        Summarizer.metrics("variance", "mean")

        .summary(F.col("numeric_features"))

        .alias("summary")

    ).first()["summary"]

    variances = np.asarray(numeric_stats["variance"])

    nonconstant_numeric = np.where(variances > 1e-12)[0].tolist()

    if len(nonconstant_numeric) < 2:

        raise ValueError("Need at least two varying numerical predictors for PCA.")

    numeric_names = [NUMERICAL_ENGINEERED[i] for i in nonconstant_numeric]

    numeric = VectorSlicer(

        inputCol="numeric_features",

        outputCol="_numeric_nonconstant",

        indices=nonconstant_numeric,

    ).transform(train)

    corr_numeric = (

        Correlation.corr(numeric, "_numeric_nonconstant").first()[0].toArray()

    )

    numeric_sd = np.sqrt(variances[nonconstant_numeric])

    covariance = corr_numeric * np.outer(numeric_sd, numeric_sd)

    matrix_csv(root / "tables/numeric_covariance.csv", covariance, numeric_names)

    matrix_csv(root / "tables/numeric_correlation.csv", corr_numeric, numeric_names)

    scaler = StandardScaler(

        inputCol="_numeric_nonconstant",

        outputCol="_numeric_standardized",

        withStd=True,

        withMean=True,

    ).fit(numeric)

    numeric = scaler.transform(numeric)

    pca = PCA(

        k=len(numeric_names), inputCol="_numeric_standardized", outputCol="pca_features"

    ).fit(numeric)

    pca.write().overwrite().save(str(root / "models/pca"))

    ratios = pca.explainedVariance.toArray()

    cumulative = np.cumsum(ratios)

    save_csv(

        root / "tables/pca_variance.csv",

        [

            {

                "component": i + 1,

                "explained_variance": float(v),

                "cumulative_variance": float(cumulative[i]),

            }

            for i, v in enumerate(ratios)

        ],

        ["component", "explained_variance", "cumulative_variance"],

    )

    loadings = pca.pc.toArray()

    save_csv(

        root / "tables/pca_loadings.csv",

        [

            dict(

                feature=name, **{"PC" + str(i + 1): float(v) for i, v in enumerate(row)}

            )

            for name, row in zip(numeric_names, loadings)

        ],

        ["feature"] + ["PC" + str(i + 1) for i in range(len(numeric_names))],

    )

    result["numeric_condition_number"] = condition_number(corr_numeric)

    result["pca_components_for_95_percent"] = int(np.searchsorted(cumulative, 0.95) + 1)

    progress("Full encoded feature collinearity and VIF selection")

    stats = train.select(

        Summarizer.metrics("variance").summary(F.col("features_raw")).alias("summary")

    ).first()["summary"]

    variance = np.asarray(stats["variance"])

    active = np.where(variance > 1e-12)[0].tolist()

    if len(active) < 2:

        raise ValueError("Fewer than two varying encoded predictors.")

    active_names = [names[i] for i in active]

    sliced = VectorSlicer(

        inputCol="features_raw", outputCol="_active", indices=active

    ).transform(train)

    corr = Correlation.corr(sliced, "_active", method="pearson").first()[0].toArray()

    if not np.isfinite(corr).all():

        raise ValueError(

            "Correlation contains non-finite entries; inspect constant/invalid predictors."

        )

    matrix_csv(root / "tables/encoded_correlation.csv", corr, active_names)

    result["encoded_condition_before_selection"] = condition_number(corr)

    kept, removed, final_vif = prune_vif(corr, active_names)

    kept_indices = [active[i] for i in kept]

    kept_names = [active_names[i] for i in kept]

    zero_variance = [

        {"feature": name, "reason": "zero variance in training", "VIF_at_removal": None}

        for i, name in enumerate(names)

        if i not in active

    ]

    save_csv(

        root / "tables/removed_predictors.csv",

        zero_variance + removed,

        ["feature", "reason", "VIF_at_removal"],

    )

    save_csv(root / "tables/final_vif.csv", final_vif, ["feature", "VIF"])

    result["final_condition_number"] = condition_number(corr[np.ix_(kept, kept)])

    result["retained_feature_count"] = len(kept_indices)

    result["max_final_vif"] = max((row["VIF"] for row in final_vif))

    result["collinearity_rule"] = (

        "drop zero variance and dependent columns, then iteratively reduce VIF to <= 10"

    )

    result["retained_feature_names"] = kept_names

    result["dummy_encoding_note"] = (

        "Encoder dropLast=True; reserved/unobserved categories can still leave dependent observed dummies. Zero-variance screening and rank/VIF selection explicitly remove those dependencies with an intercept."

    )

    save_json(

        root / "selected_features.json", {"indices": kept_indices, "names": kept_names}

    )

    selector = VectorSlicer(

        inputCol="features_raw", outputCol="selected_raw", indices=kept_indices

    )

    selection = Pipeline(

        stages=[

            selector,

            StandardScaler(

                inputCol="selected_raw",

                outputCol="selected_scaled",

                withStd=True,

                withMean=False,

            ),

        ]

    ).fit(train)

    selection.write().overwrite().save(str(root / "models/feature_selection"))

    progress(

        "Random forest importance on the full eligible classification training set"

    )

    clf_train = train.filter(F.col("label").isNotNull())

    if clf_train.select("label").distinct().count() != 2:

        raise ValueError("RF importance requires both binary classes in training.")

    forest = RandomForestClassifier(

        featuresCol="features",

        labelCol="label",

        seed=SEED,

        numTrees=30,

        maxDepth=5,

        maxBins=32,

        minInstancesPerNode=20,

    ).fit(clf_train)

    forest.write().overwrite().save(str(root / "models/importance_forest"))

    importances = forest.featureImportances.toArray()

    save_csv(

        root / "tables/rf_importance_encoded.csv",

        sorted(

            [

                {"feature": name, "importance": float(value)}

                for name, value in zip(names, importances)

            ],

            key=lambda r: -r["importance"],

        ),

        ["feature", "importance"],

    )

    groups = {}

    for name, value in zip(names, importances):

        group = next((c for c in CATEGORICAL if name.startswith(c + "_encoded_")), name)

        group = group.removesuffix("_imputed")

        groups[group] = groups.get(group, 0.0) + float(value)

    save_csv(

        root / "tables/rf_importance_grouped.csv",

        [

            {"feature": k, "importance": v}

            for k, v in sorted(groups.items(), key=lambda item: -item[1])

        ],

        ["feature", "importance"],

    )

    progress("Weather outliers via distance from KMeans centers")

    weather_indices = [NUMERICAL_ENGINEERED.index(name) for name in CLUSTER_FEATURES]

    weather = VectorSlicer(

        inputCol="numeric_scaled", outputCol="_weather", indices=weather_indices

    ).transform(train)

    km = KMeans(

        k=3,

        seed=SEED,

        featuresCol="_weather",

        predictionCol="_weather_cluster",

        maxIter=30,

    ).fit(weather)

    km.write().overwrite().save(str(root / "models/outlier_kmeans"))

    from pyspark.ml.functions import vector_to_array



    means = np.asarray(numeric_stats["mean"])

    sd = np.sqrt(variances)

    centers = km.clusterCenters()

    threshold = None

    for split in ["train", "test"]:

        current = spark.read.parquet(str(root / "prepared" / split))

        current = VectorSlicer(

            inputCol="numeric_scaled", outputCol="_weather", indices=weather_indices

        ).transform(current)

        clustered = km.transform(current)

        arr = vector_to_array(F.col("_weather"))

        distance = F.lit(0.0)

        for cluster_id, center in enumerate(centers):

            this_distance = sum(

                ((arr[j] - F.lit(float(center[j]))) ** 2 for j in range(len(center)))

            )

            distance = distance + F.when(

                F.col("_weather_cluster") == cluster_id, this_distance

            ).otherwise(0.0)

        scored = clustered.withColumn("_distance2", distance).persist(

            StorageLevel.MEMORY_AND_DISK

        )

        if split == "train":

            threshold = scored.approxQuantile("_distance2", [0.995], 0.0001)[0]

            result["outlier_squared_distance_threshold"] = threshold

        counts = (

            scored.agg(

                F.count("*").alias("rows"),

                F.sum((F.col("_distance2") > threshold).cast("long")).alias(

                    "outlier_rows"

                ),

            )

            .first()

            .asDict()

        )

        save_json(root / ("tables/outliers_" + split + ".json"), counts)

        example_columns = CLUSTER_FEATURES + [

            REGRESSION_TARGET,

            "label",

            "_weather_cluster",

            "_distance2",

        ]

        examples = (

            scored.filter(F.col("_distance2") > threshold)

            .orderBy(F.desc("_distance2"))

            .limit(30)

        )

        save_json(

            root / ("tables/outlier_examples_" + split + ".json"),

            [r.asDict() for r in examples.select(*example_columns).collect()],

        )

        scored.unpersist()

    save_json(

        root / "tables/outlier_centers.json",

        [

            {

                name: float(

                    center[j] * sd[weather_indices[j]] + means[weather_indices[j]]

                )

                for j, name in enumerate(CLUSTER_FEATURES)

            }

            for center in centers

        ],

    )

    result["outlier_decision"] = (

        "Flag distance above training 99.5th percentile; retain flagged flights initially. Rare severe weather is meaningful. Review examples before deciding on removals. Distances use training-median-imputed, standardized weather; missingness affects interpretation."

    )

    result["method_comparison"] = (

        "PCA summarizes correlated numerical predictors; compare loadings and cumulative variance. RF ranks associations with the binary target across all candidates; not a significance test. VIF detects redundant linear predictors. Carry forward the VIF-selected encoded matrix for interpretable regression, subject to reviewing removals and model performance. PCA is a numerical-only comparison, not a replacement for the categorical predictors."

    )

    result["balance_plan"] = (

        "Inspect tables/classes_train.json; later classifiers should use training-derived class weights or validation threshold selection if imbalanced. MLP cannot use weightCol. No balancing or classifier comparison is claimed complete by this Phase I run."

    )

    save_json(root / "diagnostics.json", result)

    train.unpersist()

    (root / "DIAGNOSTICS_DONE").write_text("success\n")

    progress("Diagnostics complete: " + str(root))





# Command line entry point

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--step", choices=["prepare", "diagnostics", "plots", "all"], default="prepare"

    )

    parser.add_argument("--data", default=DATA_PATH)

    parser.add_argument("--output", required=True)

    args = parser.parse_args()

    root = Path(args.output).resolve()

    root.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")

    manifest = {

        "step": args.step,

        "started_utc": stamp,

        "command": sys.argv,

        "slurm_job_id": os.getenv("SLURM_JOB_ID"),

        "node": platform.node(),

        "python": platform.python_version(),

        "status": "running",

    }

    start = time.monotonic()

    spark = None

    try:

        if args.step in ["prepare", "diagnostics", "all"]:

            from pyspark.sql import SparkSession



            spark = (

                SparkSession.builder.appName("FlightProject-Phase1-" + args.step)

                .config("spark.sql.legacy.parquet.nanosAsLong", "true")

                .config("spark.sql.session.timeZone", "UTC")

                .config(

                    "spark.sql.shuffle.partitions",

                    str(max(8, int(os.getenv("SLURM_CPUS_PER_TASK", "4")) * 4)),

                )

                .getOrCreate()

            )

            spark.sparkContext.setLogLevel("WARN")

            manifest["spark_version"] = spark.version

        if args.step in ["prepare", "all"]:

            prepare(spark, args.data, root)

        if args.step in ["diagnostics", "all"]:

            diagnose(spark, root)

        if args.step in ["plots", "all"]:

            from plots import draw



            draw(root)

        manifest["status"] = "success"

    except Exception:

        manifest["status"] = "failed"

        manifest["error"] = traceback.format_exc()

        raise

    finally:

        manifest["seconds"] = round(time.monotonic() - start, 2)

        save_json(root / "runs" / (stamp + "_" + args.step + ".json"), manifest)

        if spark:

            spark.stop()





if __name__ == "__main__":

    main()

