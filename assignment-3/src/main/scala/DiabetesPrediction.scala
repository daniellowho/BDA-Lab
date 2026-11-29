import org.apache.spark.ml.{Pipeline, PipelineModel}
import org.apache.spark.ml.classification.{DecisionTreeClassifier, LogisticRegression, RandomForestClassifier}
import org.apache.spark.ml.evaluation.MulticlassClassificationEvaluator
import org.apache.spark.ml.feature.{Imputer, StandardScaler, VectorAssembler}
import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.sql.functions._

object DiabetesPrediction {

  def section(title: String): Unit = println(s"\n===== $title =====")

  def main(args: Array[String]): Unit = {
    val spark = SparkSession.builder().appName("DiabetesPrediction").master("local[*]").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    import spark.implicits._

    val path = if (args.nonEmpty) args(0) else "data/diabetes.csv"

    // Task 2: load the dataset
    val df = spark.read.option("header", "true").option("inferSchema", "true").csv(path)
    section("Schema and sample")
    df.printSchema()
    println(s"Rows: ${df.count()}")
    df.show(5)
    df.describe().show()

    // Task 3: preprocessing. In Pima, 0 is impossible for these medical columns and means "not recorded".
    val zeroAsMissing = Seq("Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI")
    section("Missing / invalid values (nulls, and 0 in medical columns)")
    df.select(df.columns.map(c => sum(when(col(c).isNull, 1).otherwise(0)).as(c)): _*).show()
    df.select(zeroAsMissing.map(c => sum(when(col(c) === 0, 1).otherwise(0)).as(c)): _*).show()

    val cleaned = zeroAsMissing.foldLeft(df)((d, c) =>
      d.withColumn(c, when(col(c) === 0, lit(null)).otherwise(col(c)).cast("double")))
      .withColumn("label", col("Outcome").cast("double"))

    val features = Array("Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin",
      "BMI", "DiabetesPedigreeFunction", "Age")
    println(s"Input features: ${features.mkString(", ")}")
    println("Target class: Outcome (1 = diabetic, 0 = not diabetic)")
    section("Class balance")
    cleaned.groupBy("Outcome").count().orderBy("Outcome").show()

    // Task 6: train / test split
    val Array(train, test) = cleaned.randomSplit(Array(0.8, 0.2), seed = 42)
    train.cache(); test.cache()
    println(s"Train rows: ${train.count()}, Test rows: ${test.count()}")

    // Task 4: pipeline = Imputer (median) -> VectorAssembler -> StandardScaler -> classifier
    val imputer = new Imputer().setStrategy("median")
      .setInputCols(features).setOutputCols(features.map(_ + "_imp"))
    val assembler = new VectorAssembler().setInputCols(features.map(_ + "_imp")).setOutputCol("rawFeatures")
    val scaler = new StandardScaler().setInputCol("rawFeatures").setOutputCol("features")
      .setWithMean(true).setWithStd(true)

    // Task 5: three classifiers
    val models = Seq(
      "Logistic Regression" -> new LogisticRegression().setMaxIter(100),
      "Decision Tree" -> new DecisionTreeClassifier().setMaxDepth(5).setSeed(42),
      "Random Forest" -> new RandomForestClassifier().setNumTrees(100).setMaxDepth(6).setSeed(42)
    )

    def metric(pred: DataFrame, name: String): Double =
      new MulticlassClassificationEvaluator().setLabelCol("label").setPredictionCol("prediction")
        .setMetricName(name).setMetricLabel(1.0).evaluate(pred)

    // Task 7 and 8: train, evaluate, compare
    val results = models.map { case (name, clf) =>
      val model = new Pipeline().setStages(Array(imputer, assembler, scaler, clf)).fit(train)
      val pred = model.transform(test)
      val acc = new MulticlassClassificationEvaluator().setLabelCol("label").setMetricName("accuracy").evaluate(pred)
      val prec = metric(pred, "precisionByLabel")
      val rec = metric(pred, "recallByLabel")
      val f1 = 2 * prec * rec / (prec + rec)
      section(s"$name - confusion matrix (rows = actual, cols = predicted)")
      pred.groupBy("label").pivot("prediction", Seq(0.0, 1.0)).count().na.fill(0).orderBy("label").show()
      (name, model, acc, prec, rec, f1)
    }

    section("Performance comparison (test set, positive class = diabetic)")
    results.map { case (n, _, a, p, r, f) => (n, a, p, r, f) }
      .toDF("Model", "Accuracy", "Precision", "Recall", "F1")
      .select(col("Model") +: Seq("Accuracy", "Precision", "Recall", "F1").map(c => round(col(c), 4).as(c)): _*)
      .show(truncate = false)

    // Task 9: best model by F1 (balances missed diabetics against false alarms)
    val best = results.maxBy(_._6)
    println(f"Best model by F1-score: ${best._1} (F1 = ${best._6}%.4f, accuracy = ${best._3}%.4f)")

    // Task 10: predict new patients. 0 in the medical columns is treated as missing, as in training.
    section(s"Predictions for new patients using ${best._1}")
    val newPatients = Seq(
      (1, 1, 89.0, 66.0, 23.0, 94.0, 28.1, 0.167, 21),
      (2, 6, 165.0, 80.0, 35.0, 200.0, 38.5, 0.900, 52),
      (3, 2, 120.0, 70.0, 0.0, 0.0, 31.0, 0.400, 35),
      (4, 9, 180.0, 90.0, 40.0, 300.0, 42.0, 1.200, 60),
      (5, 0, 95.0, 60.0, 20.0, 80.0, 22.5, 0.200, 25)
    ).toDF("PatientID" +: features: _*)
    val newClean = zeroAsMissing.foldLeft(newPatients)((d, c) =>
      d.withColumn(c, when(col(c) === 0, lit(null)).otherwise(col(c)).cast("double")))
    val prob1 = udf((v: org.apache.spark.ml.linalg.Vector) => v(1))
    best._2.transform(newClean)
      .select(col("PatientID") +: features.map(col) :+
        round(prob1(col("probability")), 3).as("P(diabetic)") :+
        when(col("prediction") === 1.0, "Diabetic").otherwise("Not diabetic").as("Prediction"): _*)
      .show(truncate = false)

    // Feature importance from the random forest, for interpretation
    section("Random Forest feature importance")
    val rf = results.find(_._1 == "Random Forest").get._2.stages.last
      .asInstanceOf[org.apache.spark.ml.classification.RandomForestClassificationModel]
    features.zip(rf.featureImportances.toArray).sortBy(-_._2)
      .foreach { case (f, w) => println(f"$f%-26s $w%.4f") }

    spark.stop()
  }
}
