import pandas as pd

hdf_path = 'data/RMDC26_Experienced_Data_out.hdf'
with pd.HDFStore(hdf_path, mode='r') as store:
    df = store.get('selected_events')

with open('all_columns.txt', 'w') as f:
    for col in df.columns:
        f.write(f"{col}\n")
