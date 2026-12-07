"""Distributed aggregates for exploratory analysis."""

from pyspark.sql import DataFrame, functions as F

from flight_predict.eda_quality import (
    HISTOGRAM_END, HISTOGRAM_START, HISTOGRAM_WIDTH, QUANTILES, canonical_row,
    count_if, divide, eligible, row_digest, split_name,
)

CANDIDATE_KEY = ("flight_date", "airline", "flight_number", "origin", "dest", "scheduled_departure")
MIN_RANKING_FLIGHTS = 1000


def _repetition_aggregates(count_column: str = "count") -> list:
    count = F.col(count_column)
    return [
        count_if(count > 1).alias("duplicate_groups"),
        F.coalesce(F.sum(F.when(count > 1, count)), F.lit(0)).alias("rows_in_groups"),
        F.coalesce(F.sum(F.when(count > 1, count - 1)), F.lit(0)).alias("extra_rows"),
        F.coalesce(F.max(F.when(count > 1, count)), F.lit(0)).alias("largest_group"),
    ]


def duplicate_statistics(frame: DataFrame, raw: DataFrame, columns: list[str]) -> dict:
    candidates = frame.groupBy("row_hash").count().where(F.col("count") > 1)
    keys = frame.dropna(subset=list(CANDIDATE_KEY)).groupBy(*CANDIDATE_KEY).count().where(F.col("count") > 1)
    overview = {
        row["metric"]: {field: value for field, value in row.asDict().items() if field != "metric"}
        for row in candidates.agg(*_repetition_aggregates()).withColumn("metric", F.lit("hash"))
        .unionByName(keys.agg(*_repetition_aggregates()).withColumn("metric", F.lit("candidate_key")))
        .collect()
    }
    exact = {**overview["hash"], "hash_collision_groups": 0}
    if overview["hash"]["duplicate_groups"]:
        encoded = raw.select(canonical_row(columns).alias("row_values"))
        encoded = encoded.withColumn("row_hash", row_digest(F.col("row_values")))
        matched = encoded.join(candidates.select("row_hash"), "row_hash", "left_semi")
        # Compare the complete CSV values, keeping each distinct row within its hash group.
        variants = matched.groupBy("row_hash", "row_values").count()
        per_hash = variants.groupBy("row_hash").agg(
            F.count("*").alias("variants"), *_repetition_aggregates(),
        )
        exact = per_hash.agg(
            F.sum("duplicate_groups").alias("duplicate_groups"),
            F.sum("rows_in_groups").alias("rows_in_groups"),
            F.sum("extra_rows").alias("extra_rows"),
            F.max("largest_group").alias("largest_group"),
            count_if(F.col("variants") > 1).alias("hash_collision_groups"),
        ).first().asDict()
    return {
        "exact": exact, "hash_candidate_groups": overview["hash"]["duplicate_groups"],
        "candidate_key": overview["candidate_key"],
    }


def population_statistics(frame: DataFrame) -> dict:
    target, delay = F.col("target"), F.col("arr_delay")
    return frame.agg(
        F.count("*").alias("rows"),
        count_if(target == 0).alias("negative"),
        count_if(target == 1).alias("positive"),
        count_if(F.col("target_missing")).alias("missing_target"),
        count_if(~F.col("target_missing") & ~F.coalesce(target.isin(0, 1), F.lit(False))).alias("invalid_target"),
        count_if(F.col("cancelled") == 1).alias("cancelled"),
        count_if(F.col("diverted") == 1).alias("diverted"),
        count_if(eligible()).alias("eligible"),
        count_if(eligible() & (target == 1)).alias("eligible_positive"),
        F.count(delay).alias("delay_count"),
        F.min(delay).alias("delay_min"),
        F.max(delay).alias("delay_max"),
        F.avg(delay).alias("delay_mean"),
        F.stddev_samp(delay).alias("delay_sample_stddev"),
        F.percentile(delay, QUANTILES).alias("delay_quantiles"),
        count_if(delay < HISTOGRAM_START).alias("histogram_underflow"),
        count_if(delay >= HISTOGRAM_END).alias("histogram_overflow"),
        F.countDistinct("airline").alias("airlines"),
        F.countDistinct("origin").alias("origins"),
        F.countDistinct("dest").alias("destinations"),
        F.countDistinct("origin", "dest").alias("routes"),
    ).first().asDict()


def group_statistics(frame: DataFrame, *dimensions: str, rank: bool = False) -> list[dict]:
    # Only compact aggregate rows cross the JVM boundary.
    rows = frame.groupBy(*dimensions).agg(
        F.count("*").alias("flights"),
        count_if(F.col("target") == 1).alias("delayed"),
        F.avg("arr_delay").alias("mean_arr_delay_minutes"),
    ).limit(100_001).collect()
    if len(rows) > 100_000:
        raise ValueError(f"Too many aggregate groups for compact export: {dimensions}")
    records = sorted((row.asDict() for row in rows), key=lambda row: tuple(
        (row[name] is None, row[name]) for name in dimensions
    ))
    for row in records:
        row["delay_rate"] = divide(row["delayed"], row["flights"])
    if rank:
        for index, row in enumerate(sorted(records, key=lambda row: -row["flights"]), 1):
            row["volume_rank"] = index
            row["delay_rate_rank"] = None
        allowed = [
            row for row in records if row["flights"] >= MIN_RANKING_FLIGHTS
            and all(row[name] is not None for name in dimensions)
        ]
        for index, row in enumerate(sorted(allowed, key=lambda row: (-row["delay_rate"], -row["flights"])), 1):
            row["delay_rate_rank"] = index
    return records


def _distance_group(distance):
    return (
        F.when(distance.isNull() | (distance < 0), "unknown")
        .when(distance < 250, "0–249")
        .when(distance < 500, "250–499")
        .when(distance < 1000, "500–999")
        .when(distance < 1500, "1000–1499")
        .when(distance < 2000, "1500–1999")
        .when(distance < 3000, "2000–2999")
        .otherwise("3000+")
    )


def calculate_tables(frame: DataFrame) -> dict[str, list[dict]]:
    target = F.col("target")
    analysis = frame.where(eligible())
    hour = F.col("departure_hour")
    flight_date = F.col("flight_date")
    monthly = [
        row.asDict() for row in frame.groupBy("month").agg(
            F.count("*").alias("source_rows"),
            count_if(target == 0).alias("negative"),
            count_if(target == 1).alias("positive"),
            count_if(F.col("target_missing")).alias("missing_target"),
            count_if(~F.col("target_missing") & ~F.coalesce(target.isin(0, 1), F.lit(False))).alias("invalid_target"),
            count_if(eligible()).alias("flights"),
            count_if(eligible() & (target == 1)).alias("delayed"),
        ).orderBy("month").collect()
    ]
    for row in monthly:
        row["delay_rate"] = divide(row["delayed"], row["flights"])
        row["raw_known_delay_rate"] = divide(row["positive"], row["positive"] + row["negative"])
    status = frame.withColumn(
        "label_status",
        F.when(target.isin(0, 1), "known").when(F.col("target_missing"), "missing").otherwise("invalid"),
    ).groupBy("cancelled", "diverted", "label_status").count().orderBy(
        "cancelled", "diverted", "label_status",
    )
    airport_rows = []
    for location in ("origin", "dest"):
        airport_rows.extend(
            {"direction": location, **row}
            for row in group_statistics(analysis.withColumnRenamed(location, "airport"), "airport", rank=True)
        )
    distribution = frame.where(
        F.col("arr_delay").between(HISTOGRAM_START, HISTOGRAM_END) & (F.col("arr_delay") < HISTOGRAM_END)
    ).groupBy(
        (F.floor(F.col("arr_delay") / HISTOGRAM_WIDTH) * HISTOGRAM_WIDTH).alias("minutes_from")
    ).count().orderBy("minutes_from")
    time_of_day = F.when(hour.isNull(), "unknown").otherwise(
        F.element_at(F.array(*[F.lit(label) for label in ("00–05", "06–11", "12–17", "18–23")]),
                     F.floor(hour / 6).cast("int") + 1)
    )
    return {
        "monthly_statistics": monthly,
        "yearly_statistics": group_statistics(analysis.withColumn("year", F.year(flight_date)), "year"),
        "weekday_statistics": group_statistics(analysis, "weekday"),
        "hourly_statistics": group_statistics(analysis, "departure_hour"),
        "time_of_day_statistics": group_statistics(analysis.withColumn("time_of_day", time_of_day), "time_of_day"),
        "weekday_hour_statistics": group_statistics(analysis, "weekday", "departure_hour"),
        "airline_statistics": group_statistics(analysis, "airline", rank=True),
        "airport_statistics": airport_rows,
        "route_statistics": group_statistics(analysis, "origin", "dest", rank=True),
        "distance_statistics": group_statistics(analysis.withColumn("distance_miles", _distance_group(F.col("distance"))),
                                                 "distance_miles"),
        "split_statistics": group_statistics(analysis.withColumn("period", split_name(F.col("month"))), "period"),
        "cancellation_analysis": [row.asDict() for row in status.collect()],
        "arrival_delay_histogram": [
            {**row.asDict(), "minutes_to_exclusive": row["minutes_from"] + HISTOGRAM_WIDTH}
            for row in distribution.collect()
        ],
    }
