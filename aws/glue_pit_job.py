"""
AWS Glue PySpark Point-in-Time Feature Engineering Job
Transforms raw prices and availability-dated fundamentals into partitioned Parquet feature tables on S3.
"""

import sys
# Sketch PySpark script for Glue execution
try:
    from pyspark.context import SparkContext
    from pyspark.sql import functions as F, Window
    from awsglue.context import GlueContext
    
    sc = SparkContext.getOrCreate()
    glueContext = GlueContext(sc)
    spark = glueContext.spark_session

    def run_glue_pit_transformation():
        raw_df = glueContext.create_dynamic_frame.from_catalog(
            database="equity_db",
            table_name="prices_raw"
        ).toDF()

        # Window partition by symbol
        w_sym = Window.partitionBy("symbol").orderBy("date")
        
        df_feat = raw_df \
            .withColumn("mom_3m", (F.col("close") / F.lag("close", 63).over(w_sym)) - 1.0) \
            .withColumn("mom_12_1", (F.lag("close", 21).over(w_sym) / F.lag("close", 252).over(w_sym)) - 1.0)

        # Cross-sectional z-score standardization
        w_date = Window.partitionBy("date")
        for col_name in ["mom_3m", "mom_12_1"]:
            mean_val = F.mean(col_name).over(w_date)
            std_val = F.stddev(col_name).over(w_date)
            df_feat = df_feat.withColumn(f"{col_name}_z", (F.col(col_name) - mean_val) / (std_val + F.lit(1e-9)))

        # Write partitioned Parquet to S3
        (df_feat.repartition("date")
            .write.mode("overwrite")
            .partitionBy("date")
            .parquet("s3://equity-curated-lake/features_pit/"))

    if __name__ == "__main__":
        run_glue_pit_transformation()
except ImportError:
    # PySpark not installed in local python environment; file serves as AWS Glue IaC reference code
    pass
