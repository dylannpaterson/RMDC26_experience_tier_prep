import pandas as pd

hdf_path = 'data/RMDC26_Experienced_Data_out.hdf'
with pd.HDFStore(hdf_path, mode='r') as store:
    df = store.get('selected_events')

f146_cols = [c for c in df.columns if '146' in c]
print(f"Columns containing '146': {f146_cols}")
