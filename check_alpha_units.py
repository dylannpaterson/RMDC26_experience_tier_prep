import pandas as pd
import numpy as np

hdf_path = 'data/RMDC26_Experienced_Data_out.hdf'
with pd.HDFStore(hdf_path, mode='r') as store:
    df = store.get('selected_events')

if 'alpha' in df.columns:
    alpha = df['alpha'].dropna()
    print(f"Alpha range: {alpha.min():.4f} to {alpha.max():.4f}")
    print(f"Alpha mean: {alpha.mean():.4f}")

    # Check if values are mostly between -pi and pi, or 0 and 360 (or -360)
    if alpha.abs().max() > 2*np.pi + 0.1:
        print("Conclusion: Alpha is likely in DEGREES.")
    else:
        print("Conclusion: Alpha is likely in RADIANS.")
else:
    print("Alpha column not found.")
