import pandas as pd

hdf_path = 'data/RMDC26_Experienced_Data_out.hdf'
with pd.HDFStore(hdf_path, mode='r') as store:
    df = store.get('selected_events')

all_cols = df.columns.tolist()
# Filter for columns that might be separation, excluding 'source' and 'subrun'
potential_sep = [c for c in all_cols if ('sep' in c.lower() or 's_' in c.lower() or 'dist' in c.lower())
                 and 'source' not in c.lower()
                 and 'subrun' not in c.lower()]

print("Potential separation columns:")
print(potential_sep)
