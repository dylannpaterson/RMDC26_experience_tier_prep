from datasets import load_dataset_builder

try:
    # Use the dataset name from the URL
    dataset_name = "RGES-PIT/MachineLearning"
    # We only need the builder to get the features (schema)
    builder = load_dataset_builder(dataset_name)

    # The builder's info.features contains the column names and types
    features = builder.info.features

    print("Columns in the dataset:")
    for col, dtype in features.items():
        print(f"{col}: {dtype}")

except Exception as e:
    print(f"Error: {e}")
