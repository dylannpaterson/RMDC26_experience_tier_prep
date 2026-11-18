import pandas as pd
import numpy as np

hdf_path = 'data/RMDC26_Experienced_Data_out.hdf'
with pd.HDFStore(hdf_path, mode='r') as store:
    df = store.get('selected_events')

mass_col = 'lens_mass' if 'lens_mass' in df.columns else 'lens_total_mass'
max_planet_mass = -1
best_row = None

for n in range(3):
    q_col = f'planet_{n}_q'
    if q_col in df.columns:
        # Calculate masses for all planets of this index
        masses = df[q_col] * df[mass_col]
        idx_max = masses.idxmax()
        val_max = masses.max()

        if val_max > max_planet_mass:
            max_planet_mass = val_max
            best_row = df.loc[idx_max]
            planet_idx = n

print(f"Largest planet mass: {max_planet_mass:.4f} M_sun")
print(f"Found in Planet {planet_idx}")
print(f"Associated Lens Mass: {best_row[mass_col]:.4f} M_sun")
print(f"Mass Ratio (q): {best_row[f'planet_{planet_idx}_q']:.4f}")
print(f"Event ID: {best_row['event_id']}")
if 'event_name' in best_row:
    print(f"Event Name: {best_row['event_name']}")
