import pandas as pd

hdf_path = 'data/RMDC26_Experienced_Data_out.hdf'
with pd.HDFStore(hdf_path, mode='r') as store:
    df = store.get('selected_events')

if 'planet_0_s0' in df.columns:
    print(f"planet_0_s0 stats:\n{df['planet_0_s0'].describe()}")
else:
    print("planet_0_s0 not found")

# Also check if there are others
s0_cols = [c for c in df.columns if '_s0' in c]
print(f"All s0 columns: {s0_cols}")
