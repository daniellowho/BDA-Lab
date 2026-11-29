# Assignment 2: Retail Sales Analysis Using Spark DataFrames

A Scala application that uses the Spark SQL DataFrame API to analyse retail sales transactions.

## Project structure

```
assignment-2/
├── build.sbt                        # Scala 2.12.18, Spark 3.5.1 (spark-sql)
├── project/build.properties         # sbt 1.10.2
├── data/sales.csv                   # dataset (200 transactions)
├── src/main/scala/SalesAnalysis.scala
├── output.txt                       # full console output of a run
└── screenshots/                     # Spark UI: jobs, DAG, stages, storage, SQL plan
```

## Dataset

`data/sales.csv` is a synthetic dataset made for this assignment. It has 200 transactions across 5 categories, 18 products and 6 store locations (Jan–Oct 2026).

Columns: `TransactionID, ProductName, Category, StoreLocation, QuantitySold, UnitPrice, TransactionDate`

Ten rows have deliberate problems so the cleaning step has something to find: missing values, a negative quantity, a negative price, a non-numeric quantity (`abc`) and an impossible date (`2026-13-45`).

## How to run

```bash
cd assignment-2
sbt run
# keep the Spark UI (http://localhost:4040) open for 120 s after the run:
HOLD_UI_SECONDS=120 sbt run
```

## Tasks and where they're done

| # | Task | Implementation |
|---|---|---|
| 1 | CSV dataset | `data/sales.csv` |
| 2 | Load into a DataFrame | `spark.read.option("header","true").csv(path)` |
| 3a | Schema and structure | `printSchema`, `count`, `columns`, `show` |
| 3b | Missing / invalid values | Null/blank count per column. `cast` turns bad numbers into null; `to_date` turns bad dates into null. Rows with quantity or price ≤ 0 are also flagged. |
| 3c | Total per transaction | `withColumn("TotalAmount", QuantitySold * UnitPrice)` |
| 3d | Revenue by category | `groupBy("Category").agg(sum(...))` |
| 3e | Top 5 products | `groupBy("ProductName").agg(sum("QuantitySold")).orderBy(desc).limit(5)` |
| 3f | Revenue by location | `groupBy("StoreLocation").agg(sum(...))` |
| 3g | Total > ₹10,000 | `filter(col("TotalAmount") > 10000)` |
| 4 | Group, aggregate, sort, filter | Category × location with revenue > 50,000; monthly revenue |
| 5 | RDD vs DataFrame | The same "revenue by category" query written both ways and timed |
| 6 | Execution plan and DAG | `explain("extended")` plus the Spark UI screenshots |
| 7 | Lazy evaluation and optimisation | The plan is built in about 12 ms with no job run; `count()` triggers the job |

## Key results

| Category | Revenue (₹) |
|---|---|
| Electronics | 28,66,500 |
| Home & Kitchen | 3,60,400 |
| Clothing | 1,90,712 |
| Groceries | 1,41,539 |
| Books | 64,110 |

- 10 invalid rows were removed, leaving 190 clean rows.
- 49 transactions are over ₹10,000.
- The top seller by units is Tea 250g (77 units). Mixer Grinder is the top non-grocery item (62 units, ₹1,98,400).
- Bengaluru (₹8,08,634) and Delhi (₹8,06,728) have the highest revenue.

See [output.txt](output.txt) for the full output.

## Spark UI screenshots

| | |
|---|---|
| Jobs | ![](screenshots/01-jobs.png) |
| Job DAG (shuffle = 2 stages) | ![](screenshots/02-job-dag.png) |
| Stage DAG | ![](screenshots/03-stage-dag.png) |
| Cached DataFrame (Storage) | ![](screenshots/05-storage.png) |
| SQL queries | ![](screenshots/07-sql.png) |
| Physical plan graph | ![](screenshots/08-sql-plan.png) |

## RDD vs DataFrame

| | RDD | DataFrame |
|---|---|---|
| Data model | A distributed collection of JVM objects with no schema | Distributed rows with a named, typed schema |
| API | Functional (`map`, `reduceByKey`) with arbitrary lambdas | Declarative (`select`, `groupBy`, `agg`) and SQL |
| Optimisation | None. Spark can't look inside the lambdas, so the code runs exactly as written. | The Catalyst optimizer rewrites the plan: predicate pushdown, column pruning, constant folding, join selection |
| Execution | Interpreted closures over Java objects | Tungsten whole-stage code generation (`WholeStageCodegen` in the plan) running on a compact binary row format |
| Memory | Java objects carry GC and serialization overhead | Off-heap / binary storage that is much more compact |
| Type safety | Checked at compile time | Column names are only checked at runtime (Datasets add compile-time checks) |
| Best for | Unstructured data and low-level control | Structured or tabular data, which covers most analytics work |

**Measured on this dataset (warm run):** RDD took about 100 ms and the DataFrame took about 300 ms for the same query, and both gave identical results. With only 190 rows, the DataFrame's fixed planning cost (analysis, optimisation, code generation, and adaptive query execution with a 200-partition shuffle) is larger than the work itself. As the data grows, the DataFrame pulls ahead because Catalyst and Tungsten cut the amount of data read, shuffled and stored.

## Lazy evaluation and how Spark optimises DataFrame queries

Transformations such as `filter`, `select`, `withColumn` and `groupBy` only build a **logical plan**. Nothing runs until an action such as `show`, `count`, `collect` or `write`. In this run, building `filter → select → filter` took 12 ms without starting any job, and the job only ran on `count()`.

When the action is called, the query goes through **Catalyst**:

1. **Parsed logical plan:** the operations exactly as written (two separate `Filter`s).
2. **Analyzed logical plan:** column names and types are resolved against the schema.
3. **Optimized logical plan:** rule-based rewrites. In our output:
   - the two filters (`Category = Electronics` and `TotalAmount > 20000`) are **merged into one `Filter`**;
   - `isnotnull` checks are **inferred automatically**;
   - **column pruning**: `InMemoryTableScan` reads only the 5 columns that are needed, not all 7;
   - on the source side, the validity checks are **pushed down to the CSV scan** (`PushedFilters: [IsNotNull(QuantitySold), ...]`).
4. **Physical plan:** Spark chooses physical operators (`HashAggregate`, `Exchange` for the shuffle, `BroadcastHashJoin` for joins), and **Adaptive Query Execution** (`AdaptiveSparkPlan`) can re-optimise at runtime. For example, it can coalesce shuffle partitions.
5. **Code generation:** operators inside a `WholeStageCodegen` box are fused into a single generated Java function, so they run without per-row virtual calls.

The SQL / DataFrame tab in the Spark UI ([08-sql-plan.png](screenshots/08-sql-plan.png)) shows the plan as a graph with per-operator metrics. For example, `InMemoryTableScan` outputs 190 rows and the `Filter` outputs 26.
