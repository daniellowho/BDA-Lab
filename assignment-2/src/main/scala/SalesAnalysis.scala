import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.sql.functions._

object SalesAnalysis {

  def section(title: String): Unit = println(s"\n===== $title =====")

  def time[T](block: => T): (T, Long) = {
    val t0 = System.nanoTime(); val r = block; (r, (System.nanoTime() - t0) / 1000000)
  }

  def main(args: Array[String]): Unit = {
    val spark = SparkSession.builder().appName("RetailSalesAnalysis").master("local[*]").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    import spark.implicits._

    val path = if (args.nonEmpty) args(0) else "data/sales.csv"

    // Task 2: load CSV into a DataFrame. Everything is read as string first so bad values can be detected.
    val raw = spark.read.option("header", "true").csv(path)

    // Task 3a: schema and structure
    section("Schema (raw)")
    raw.printSchema()
    println(s"Rows: ${raw.count()}, Columns: ${raw.columns.length}")
    raw.show(10, truncate = false)

    // Task 3b: missing / invalid values
    section("Missing values per column")
    raw.select(raw.columns.map(c => sum(when(col(c).isNull || trim(col(c)) === "", 1).otherwise(0)).as(c)): _*).show()

    val typed = raw
      .withColumn("QuantitySold", col("QuantitySold").cast("int"))
      .withColumn("UnitPrice", col("UnitPrice").cast("double"))
      .withColumn("TransactionDate", to_date(col("TransactionDate"), "yyyy-MM-dd"))

    val isValid = col("ProductName").isNotNull && col("Category").isNotNull && col("StoreLocation").isNotNull &&
      col("QuantitySold") > 0 && col("UnitPrice") > 0 && col("TransactionDate").isNotNull // > 0 is false/null for null too
    val invalid = typed.filter(!coalesce(isValid, lit(false)))
    section(s"Missing or invalid rows (${invalid.count()}) - removed before analysis")
    invalid.join(raw.select("TransactionID", "QuantitySold", "UnitPrice", "TransactionDate")
        .toDF("TransactionID", "rawQty", "rawPrice", "rawDate"), "TransactionID")
      .select("TransactionID", "ProductName", "Category", "StoreLocation", "rawQty", "rawPrice", "rawDate")
      .orderBy("TransactionID").show(truncate = false)

    val sales = typed.filter(isValid).cache()
    println(s"Clean rows: ${sales.count()}")
    sales.printSchema()

    // Task 3c: total sales amount per transaction
    section("Total sales amount per transaction")
    val withTotal = sales.withColumn("TotalAmount", col("QuantitySold") * col("UnitPrice"))
    withTotal.orderBy("TransactionID").show(10)

    // Task 3d: revenue by category
    section("Total revenue by category")
    withTotal.groupBy("Category").agg(round(sum("TotalAmount"), 2).as("Revenue"), count("*").as("Transactions"))
      .orderBy(desc("Revenue")).show(truncate = false)

    // Task 3e: top 5 best-selling products (by units sold)
    section("Top 5 best-selling products")
    withTotal.groupBy("ProductName").agg(sum("QuantitySold").as("UnitsSold"), sum("TotalAmount").as("Revenue"))
      .orderBy(desc("UnitsSold"), desc("Revenue")).limit(5).show(truncate = false)

    // Task 3f: revenue by location
    section("Location-wise revenue")
    withTotal.groupBy("StoreLocation").agg(sum("TotalAmount").as("Revenue"))
      .orderBy(desc("Revenue")).show(truncate = false)

    // Task 3g: transactions over 10,000
    section("Transactions with total amount > 10,000")
    val big = withTotal.filter(col("TotalAmount") > 10000)
    println(s"Count: ${big.count()}")
    big.orderBy(desc("TotalAmount")).show(10, truncate = false)

    // Task 4: grouping + aggregation + sorting + filtering in one query
    section("Grouping, aggregation, sorting and filtering: category x location with revenue > 50,000")
    withTotal.groupBy("Category", "StoreLocation")
      .agg(sum("TotalAmount").as("Revenue"), avg("QuantitySold").as("AvgQty"))
      .filter(col("Revenue") > 50000)
      .orderBy(col("Category"), desc("Revenue"))
      .show(50, truncate = false)

    section("Monthly revenue")
    withTotal.groupBy(date_format(col("TransactionDate"), "yyyy-MM").as("Month"))
      .agg(sum("TotalAmount").as("Revenue")).orderBy("Month").show()

    // Task 5: RDD vs DataFrame - same "revenue by category" computed both ways
    section("RDD vs DataFrame: revenue by category")
    val rdd = withTotal.select("Category", "TotalAmount").rdd.map(r => (r.getString(0), r.getDouble(1)))
    def rddQuery() = rdd.reduceByKey(_ + _).collect().sortBy(-_._2)
    def dfQuery() = withTotal.groupBy("Category").agg(sum("TotalAmount").as("Revenue")).orderBy(desc("Revenue")).collect()
    rddQuery(); dfQuery() // warm-up run so JIT and first-job setup don't skew the timing
    val (rddRes, rddMs) = time(rddQuery())
    val (dfRes, dfMs) = time(dfQuery())
    println(f"RDD result       (${rddMs}%4d ms): ${rddRes.map { case (c, v) => f"$c=$v%.0f" }.mkString(", ")}")
    println(f"DataFrame result (${dfMs}%4d ms): ${dfRes.map(r => f"${r.getString(0)}=${r.getDouble(1)}%.0f").mkString(", ")}")
    println("RDD: plain JVM objects, no schema, the lambdas are a black box to Spark, so no optimisation.")
    println("DataFrame: has a schema, Catalyst optimises the plan and Tungsten stores rows in compact binary form.")

    // Tasks 6 and 7: execution plan and lazy evaluation
    section("Lazy evaluation")
    val (lazyDf, buildMs) = time(withTotal.filter(col("Category") === "Electronics")
      .select("ProductName", "StoreLocation", "TotalAmount")
      .filter(col("TotalAmount") > 20000))
    println(s"Built a filter -> select -> filter query in $buildMs ms. No job has run yet (it is just a plan).")

    section("Execution plan (explain extended)")
    lazyDf.explain("extended")
    println("In the optimized plan, Catalyst has merged the two filters into one and pushed them down,")
    println("and column pruning reads only the columns that are needed.")

    val (n, runMs) = time(lazyDf.count())
    println(s"count() action ran the job in $runMs ms -> $n rows")

    val hold = sys.env.get("HOLD_UI_SECONDS").map(_.toInt).getOrElse(0)
    if (hold > 0) {
      println(s"\nSpark UI at http://localhost:4040 for $hold seconds")
      Thread.sleep(hold * 1000L)
    }
    spark.stop()
  }
}
