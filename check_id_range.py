import pandas as pd

hdf_path = 'data/RMDC26_Experienced_Data_out.hdf'
with pd.HDFStore(hdf_path, mode='r') as store:
    df = store.get('selected_events')

print(f"Total records: {len(df)}")
print(f"Event ID range: {df['event_id'].min()} to {df['event_id'].max()}")
print(f"Unique Event IDs count: {df['event_id'].nunique()}")
