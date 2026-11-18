import pandas as pd

hdf_path = 'data/RMDC26_Experienced_Data_out.hdf'
with pd.HDFStore(hdf_path, mode='r') as store:
    df = store.get('selected_events')

# Check for lens2 columns
lens2_cols = [c for c in df.columns if 'lens2_' in c]
print(f"Lens2 columns found: {lens2_cols}")

# Let's look at a few events that have 'planets' with q > 0.06
too_big_mask = (df['planet_0_q'] > 0.06) | (df['planet_1_q'] > 0.06) | (df['planet_2_q'] > 0.06)
too_big = df[too_big_mask].head(5)

print("\nSample of events with 'planets' having q > 0.06:")
cols_to_show = ['event_id', 'lens_mass', 'lens_q', 'planet_0_q', 'planet_1_q', 'planet_2_q']
# Add lens2 columns if they exist
cols_to_show += [c for c in lens2_cols if c in df.columns]
print(too_big[cols_to_show])

# Check if lens_is_binary is correlated with high q planets
print(f"\nFraction of 'too big' planets in binary lenses: {len(too_big[too_big['lens_is_binary'] == 1]) / len(too_big):.2%}")
