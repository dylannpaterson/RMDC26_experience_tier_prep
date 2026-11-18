import pandas as pd

hdf_path = 'data/RMDC26_Experienced_Data_out.hdf'
with pd.HDFStore(hdf_path, mode='r') as store:
    df = store.get('selected_events')

for n in range(3):
    s_col = f'planet_{n}_s0'
    q_col = f'planet_{n}_q'
    if s_col in df.columns and q_col in df.columns:
        subset = df[[s_col, q_col]].dropna()
        print(f"\n--- Planet {n} ---")
        print(f"Count: {len(subset)}")
        print(f"q range: {subset[q_col].min():.2e} to {subset[q_col].max():.2e}")
        print(f"s range: {subset[s_col].min():.2e} to {subset[s_col].max():.2e}")
        print(f"q mean: {subset[q_col].mean():.2e}")

        # Check for q >= 0.1 (typically considered binary stars rather than planets)
        binaries = subset[subset[q_col] >= 0.1]
        print(f"Entries with q >= 0.1: {len(binaries)}")
