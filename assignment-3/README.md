# Assignment 3: Healthcare Disease Prediction Using Apache Spark MLlib

A Spark MLlib pipeline in Scala that predicts whether a patient is likely to have diabetes. It uses the Pima Indians Diabetes Dataset.

## Project structure

```
assignment-3/
├── build.sbt                             # Scala 2.12.18, Spark 3.5.1 (spark-mllib)
├── project/build.properties              # sbt 1.10.2
├── data/diabetes.csv                     # Pima Indians Diabetes dataset (768 rows)
├── src/main/scala/DiabetesPrediction.scala
└── output.txt                            # full console output of a run
```

## Dataset

**Pima Indians Diabetes Database** from the National Institute of Diabetes and Digestive and Kidney Diseases. It contains 768 female patients of Pima Indian heritage, aged 21 and over.

- Original source (Kaggle / UCI): https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database
- File used (raw CSV): https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv (a header row was added)

| Feature | Meaning |
|---|---|
| Pregnancies | Number of pregnancies |
| Glucose | Plasma glucose concentration (2 h oral glucose tolerance test) |
| BloodPressure | Diastolic blood pressure (mm Hg) |
| SkinThickness | Triceps skin fold thickness (mm) |
| Insulin | 2-hour serum insulin (µU/ml) |
| BMI | Body mass index |
| DiabetesPedigreeFunction | Diabetes likelihood based on family history |
| Age | Age in years |
| **Outcome** (target) | 1 = diabetic, 0 = not diabetic (268 / 500) |

## How to run

```bash
cd assignment-3
sbt run
```

## Pipeline

```
CSV ─► DataFrame ─► mark invalid zeros as null ─► randomSplit 80/20
                                                      │
          ┌───────────────── Pipeline ────────────────┘
          ▼
   Imputer (median) ─► VectorAssembler ─► StandardScaler ─► Classifier
                                                            ├─ LogisticRegression
                                                            ├─ DecisionTreeClassifier
                                                            └─ RandomForestClassifier
          ▼
   MulticlassClassificationEvaluator (accuracy, precision, recall, F1)
```

### Preprocessing (task 3)

- **Nulls:** there are no null values.
- **Invalid values:** a value of 0 is physiologically impossible for Glucose (5 rows), BloodPressure (35), SkinThickness (227), Insulin (374) and BMI (11). These zeros are converted to null.
- **Handling missing values:** an `Imputer` with the **median** strategy fills them in. The Imputer is part of the pipeline, so the medians are learned from the training set only, which avoids leaking information from the test set.
- **Features / target:** the 8 columns above are the features and `Outcome` is the target (cast to `label`).
- **MLlib format:** `VectorAssembler` builds a single `features` vector column, and `StandardScaler` scales it to zero mean and unit variance.

## Results (test set: 123 rows, seed 42)

| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| Logistic Regression | 0.7967 | **0.7813** | 0.5814 | 0.6667 |
| **Decision Tree** | **0.8049** | 0.6939 | **0.7907** | **0.7391** |
| Random Forest | 0.7805 | 0.7500 | 0.5581 | 0.6400 |

Precision, recall and F1 are calculated for the positive class (diabetic).

**Best model: Decision Tree.** It has the highest F1-score and accuracy. Its biggest advantage is recall: it finds 34 of the 43 diabetic patients in the test set, while Logistic Regression finds 25 and Random Forest finds 24. In disease screening, a missed diabetic (false negative) usually costs more than a false alarm, so recall and F1 are the most important measures here.

### Predictions for new patients (task 10)

| Patient | Glucose | BMI | Age | P(diabetic) | Prediction |
|---|---|---|---|---|---|
| 1 | 89 | 28.1 | 21 | 0.009 | Not diabetic |
| 2 | 165 | 38.5 | 52 | 0.870 | Diabetic |
| 3 | 120 | 31.0 | 35 | 0.600 | Diabetic (SkinThickness and Insulin missing, so imputed) |
| 4 | 180 | 42.0 | 60 | 0.870 | Diabetic |
| 5 | 95 | 22.5 | 25 | 0.009 | Not diabetic |

### Interpretation

- **Glucose** is by far the strongest predictor (Random Forest importance 0.35), followed by **Age** and **BMI** (about 0.15 each) and **DiabetesPedigreeFunction** (0.10). This matches medical knowledge: high blood sugar, obesity, age and family history are the main risk factors for type 2 diabetes.
- All three models reach roughly 78–80% accuracy. However, the dataset is imbalanced (65% non-diabetic), so accuracy alone overstates performance. Logistic Regression and Random Forest lean toward predicting "not diabetic", which gives them high precision but low recall.
- With only 123 test rows, the gaps between models are small and depend on the random split. Cross-validation (`CrossValidator`) and class weighting would give more reliable estimates.

## How Spark MLlib supports distributed ML (task 11)

- **DataFrames as input:** training data is a distributed DataFrame split into partitions across executors. The same code runs on a laptop (`local[*]`) or on a YARN or Kubernetes cluster with thousands of cores.
- **Pipelines:** `Pipeline` chains Transformers (Imputer, VectorAssembler, StandardScaler) and Estimators (the classifiers) into one reusable object. `fit` learns every stage and `transform` applies them, so the training and prediction steps are always identical. A fitted `PipelineModel` can be saved and loaded.
- **Distributed algorithms:**
  - *Logistic Regression* is trained with L-BFGS. In each iteration, every executor computes the gradient over its own partitions, and the results are combined with `treeAggregate`. Only the small gradient vectors travel over the network, never the data.
  - *Decision Tree and Random Forest* bin each feature into a histogram. Executors compute split statistics for their partitions in parallel, the statistics are aggregated, and the driver picks the best split. Random Forest trains many trees in parallel on bootstrap samples.
  - *Imputer and StandardScaler* compute medians and mean/variance with distributed aggregations (approximate quantiles for the median).
- **Caching:** iterative algorithms make many passes over the training set, so `train.cache()` keeps it in executor memory instead of re-reading it on every pass.
- **Scalability:** the work is data-parallel and only summary statistics are shuffled. Adding executors therefore increases throughput almost linearly, and datasets far larger than a single machine's memory can be processed.
