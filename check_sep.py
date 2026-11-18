import pandas as pd

hdf_path = 'data/RMDC26_Experienced_Data_out.hdf'
with pd.HDFStore(hdf_path, mode='r') as store:
    df = store.get('selected_events')

# Search for s, rho, and other separation-related columns
sep_cols = [c for c in df.columns if 'rho' in c.lower() or 'sep' in c.lower() or 's_' in c.lower()]
print(f"Separation related columns: {sep_cols}")

# Check source magnitudes for CMD
source_mag_cols = [c for c in df.columns if 'source_combined' in c]
print(f"Source magnitude columns: {source_mag_cols}")

# Check lens mass and dist
print(f"Lens mass column: {'lens_mass' in df.columns}")
print(f"Lens total mass column: {'lens_total_mass' in df.columns}")
print(f"Lens dist column: {'lens_dist' in df.columns}")
print(f"Lens q column: {'lens_q' in df.columns}")
