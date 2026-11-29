import org.apache.spark.{SparkConf, SparkContext}
import org.apache.spark.rdd.RDD

// Task 1: entity class
case class Student(studentId: Int, name: String, department: String, semester: Int, marks: Int)

object StudentAnalysis {

  def section(title: String): Unit = println(s"\n===== $title =====")

  def main(args: Array[String]): Unit = {
    val conf = new SparkConf().setAppName("StudentAcademicPerformance").setMaster("local[*]")
    val sc = new SparkContext(conf)
    sc.setLogLevel("WARN")

    val path = if (args.nonEmpty) args(0) else "data/students.csv"

    // Task 2: create Student objects and convert to RDD (4 partitions to show distribution)
    val students: RDD[Student] = sc.textFile(path, 4)
      .filter(!_.startsWith("studentId"))
      .map(_.split(","))
      .map(f => Student(f(0).trim.toInt, f(1).trim, f(2).trim, f(3).trim.toInt, f(4).trim.toInt))
      .cache()

    // Task 3: RDD operations
    section("All student records")
    students.collect().foreach(println)

    section("Students with marks > 75")
    val toppers = students.filter(_.marks > 75)
    toppers.collect().foreach(println)

    section("Total students per department")
    val deptCount = students.map(s => (s.department, 1)).reduceByKey(_ + _)
    deptCount.collect().sortBy(_._1).foreach { case (d, c) => println(f"$d%-5s -> $c") }

    section("Average marks")
    val avg = students.map(_.marks.toDouble).mean()
    println(f"Average marks of all students: $avg%.2f")

    section("Student with highest marks")
    println(students.reduce((a, b) => if (a.marks >= b.marks) a else b))

    // Task 4: transformations vs actions
    section("Transformations vs Actions")
    println("Transformations (lazy, return a new RDD): map, filter, reduceByKey")
    println("Actions (trigger a job, return a value to the driver): collect, count, reduce, mean")
    val upper: RDD[String] = students.map(_.name.toUpperCase) // transformation -> RDD, nothing runs
    println(s"map() returned: ${upper.getClass.getSimpleName} (no job executed yet)")
    println(s"count() returned: ${upper.count()} (job executed)")

    // Task 5: lazy evaluation
    section("Lazy evaluation")
    val counter = sc.longAccumulator("mapCalls")
    val chained = students
      .map { s => counter.add(1); s }
      .filter(_.semester == 5)
      .map(s => (s.name, s.marks + 5)) // grace marks
    println(s"After defining map -> filter -> map, map was called ${counter.value} times (nothing ran)")
    val result = chained.collect()
    println(s"After collect(), map was called ${counter.value} times")
    result.foreach(println)

    // Task 6: DAG / lineage
    section("DAG lineage of department-wise average (has a shuffle)")
    val deptAvg = students.map(s => (s.department, (s.marks, 1)))
      .reduceByKey((a, b) => (a._1 + b._1, a._2 + b._2))
      .mapValues { case (sum, n) => sum.toDouble / n }
    println(deptAvg.toDebugString)
    deptAvg.collect().sortBy(_._1).foreach { case (d, a) => println(f"$d%-5s avg = $a%.2f") }

    // Task 7: distribution across partitions
    section("Distribution across partitions")
    println(s"Number of partitions: ${students.getNumPartitions}")
    students.mapPartitionsWithIndex((i, it) => Iterator((i, it.map(_.studentId).toList)))
      .collect().foreach { case (i, ids) => println(s"Partition $i -> ${ids.size} records: $ids") }

    val hold = sys.env.get("HOLD_UI_SECONDS").map(_.toInt).getOrElse(0)
    if (hold > 0) {
      println(s"\nSpark UI (DAG/stages) at http://localhost:4040 for $hold seconds")
      Thread.sleep(hold * 1000L)
    }
    sc.stop()
  }
}
