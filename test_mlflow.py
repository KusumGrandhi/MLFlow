import mlflow

# Point to the SQL-backed server
mlflow.set_tracking_uri("http://127.0.0.1:5000")

# Create a test experiment
mlflow.set_experiment("test_experiment")

# Create a test run
with mlflow.start_run(run_name="test_run"):
    mlflow.log_param("test_param", "hello")
    mlflow.log_metric("test_metric", 1.0)
    print("✓ Test run created successfully!")

print("\nNow open http://127.0.0.1:5000 to see the experiment")
