import pandas as pd

hdf_path = 'data/RMDC26_Experienced_Data_out.hdf'
with pd.HDFStore(hdf_path, mode='r') as store:
    df = store.get('selected_events')

cols = df.columns.tolist()
for i in range(0, len(cols), 100):
    print(f"--- Columns {i} to {i+100} ---")
    print(cols[i:i+100])
