import pandas as pd

hdf_path = 'data/RMDC26_Experienced_Data_out.hdf'
with pd.HDFStore(hdf_path, mode='r') as store:
    df = store.get('selected_events')

# We are looking for:
# 1. s (separation) and q (mass ratio)
# 2. Lens Mass
# 3. Lens Distance
# 4. CMD data (magnitudes)

# Check columns containing 'q', 'mass', 'dist', 's', 'separation'
interesting_keywords = ['q', 'mass', 'dist', 'sep', 's_']
cols = [c for c in df.columns if any(k in c.lower() for k in interesting_keywords)]

print("Potential columns for s, q, mass, distance:")
print(cols)

# Print statistics for these columns
print("\nStatistics:")
print(df[cols].describe())

# Print magnitude columns for CMD
mag_cols = [c for c in df.columns if 'combined' in c and any(f in c for f in ['_j', '_h', '_k', '_v', '_i', '_r', '_g'])]
print("\nPotential Magnitude columns for CMD:")
print(mag_cols)
