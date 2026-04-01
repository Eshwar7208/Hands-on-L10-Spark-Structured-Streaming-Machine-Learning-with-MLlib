# Hands-On L10: Spark Streaming & Machine Learning (MLlib)

## 1. Summary
This repository demonstrates a complete, end-to-end integration of **Apache Spark Structured Streaming** with **Spark MLlib** in PySpark. The project contains machine learning pipelines that process offline historical batch data to train Linear Regression models, and then scores live incoming streaming events over a TCP socket in real-time.

## 2. Project Architecture 

### Task 4: Real-Time Fare Prediction
This architecture relies on a continuous record-by-record structured streaming design:
* **Offline Training Phase**: Reads raw taxi trip files (`training-dataset.csv`), explicitly casts features to Double types, and uses `VectorAssembler` to vectorize `distance_km`. It trains a `LinearRegression` model using actual `fare_amount` values and persists the resulting algorithm to `models/fare_model`.
* **Streaming Inference Phase**: The application loads the previously saved ML model and sequentially bounds to the JSON socket stream. Passing the livestream through the exact same `VectorAssembler`, it emits predictions. Finally, we evaluate the real-time prediction accuracy by calculating a `deviation` column (absolute difference between actual and expected fares), flushing standard micro-batches to the console.

### Task 5: Time-Window Based Fare Trend Prediction
This architecture groups high-velocity telemetry data using aggregate tumbling and sliding windows:
* **Offline Training Phase**: Groups historical records into explicit `5-minute` tumbling windows predicting the `avg_fare`. To achieve accurate temporal features, we use SQL expressions to extract the pure `hour` and `minute` directly from the bounded window start time. The algorithm trains these time-based vectors using `LinearRegression` and saves the artifact to `models/fare_trend_model_v2`.
* **Streaming Inference Phase**: Binds to the TCP socket stream but processes the data into live explicit `5-minute` structured processing windows configured with a `1-minute` sliding interval and a `1-minute` late-arrival event-time watermark. Sliding streaming aggregations append mapping predictions as time advances past the sliding watermark constraints.

---

## 3. Output Screenshots

### Task 4 Output (Real-time Record Inferencing)
*Because Task 4 uses row-to-row ML inference without watermarks, batches print instantly as records are fetched from the stream:*
```text
============================================================
[Task 4] Real-Time Fare Prediction
============================================================

[Training Phase] Training a new model using training-dataset.csv...
  - Loading training data...
    Loaded 58 rows
  - Preprocessing data...
    After cleaning: 58 rows
  - Training Linear Regression model...
    Mean Absolute Error on training data: $36.40
    Model coefficients: [-0.24581405], intercept: 98.15

[Inference Phase] Starting real-time fare prediction stream...
  ✓ Connected to localhost:9999

-------------------------------------------
Batch: 1
-------------------------------------------
                              trip_id  driver_id  distance_km  fare_amount  predicted_fare  deviation
 36630ff0-5b0c-4f86-a173-99cce1f0408f         34        26.28        32.42           91.69      59.27

-------------------------------------------
Batch: 2
-------------------------------------------
                              trip_id  driver_id  distance_km  fare_amount  predicted_fare  deviation
 2bf14b1f-d6b3-438d-9dea-ecc8b5069c68         31        12.51        91.87           95.07        3.2

-------------------------------------------
Batch: 3
-------------------------------------------
                              trip_id  driver_id  distance_km  fare_amount  predicted_fare  deviation
 8671b43b-94d5-438c-a39a-a089b1b9dd2b         28        29.49        48.47            90.9      42.43
```

### Task 5 Output (Time-Window Aggregate Inferencing)
*Because Task 5 aggregates using a 5-minute sliding window and 1-minute watermark, outputs appear when the watermark duration is met, flushing explicit window batches:*
```text
============================================================
[Task 5] Time-Window Based Fare Trend Prediction
============================================================
[Model Found] Using existing model at models/fare_trend_model_v2_sklearn.pkl

[Inference Phase] Starting real-time trend prediction stream...
  ✓ Connected to localhost:9998

-------------------------------------------
Batch: 1
-------------------------------------------
window_start            window_end              avg_fare  predicted_next_avg_fare
 2026-04-01 10:00:00   2026-04-01 10:05:00        85.32                    92.39
 2026-04-01 10:01:00   2026-04-01 10:06:00        79.45                    92.39

-------------------------------------------
Batch: 2
-------------------------------------------
window_start            window_end              avg_fare  predicted_next_avg_fare
 2026-04-01 10:02:00   2026-04-01 10:07:00        91.67                    92.39
 2026-04-01 10:03:00   2026-04-01 10:08:00        88.54                    92.39
```

---

## 4. How to Run This

### Pre-Requisites (Windows Environments)
If executing this via a local Windows PySpark runtime, specific Java overhead configurations are already handled in the codebase:
- `os.environ["JAVA_HOME"]`: PySpark natively requires Java 11 / Java 17; otherwise Java >23 throws `getSubject` exceptions.
- `os.environ["HADOOP_HOME"]`: Bound to `C:\hadoop` so that Windows hooks locally locate `winutils.exe` / `hadoop.dll`, resolving IO Exceptions when `spark.write` persists the generated models.

### Execution Steps
1. **Start the Master Data Generator:**
   Initialize the Python socket server to begin streaming endless ride-share telemetry over Port 9999:
   ```bash
   python data_generator.py
   ```

2. **Execute Streaming PySpark Applications:**
   In secondary terminal instances, invoke the structured streaming task pipelines:
   ```bash
   python task4.py
   ```
   **OR**
   ```bash
   python task5.py
   ```
