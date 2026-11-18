import pandas as pd

hdf_path = 'data/RMDC26_Experienced_Data_out.hdf'
try:
    with pd.HDFStore(hdf_path, mode='r') as store:
        keys = store.keys()
        print(f"Keys in HDF5: {keys}")
        if keys:
            key = keys[0]
            df = store.get(key)
            print(f"DataFrame shape: {df.shape}")
            print("\nColumns:")
            print(df.columns.tolist())
            print("\nFirst 5 rows:")
            print(df.head())
except Exception as e:
    print(f"Error reading HDF5: {e}")
