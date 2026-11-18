import pandas as pd

hdf_path = 'data/RMDC26_Experienced_Data_out.hdf'
with pd.HDFStore(hdf_path, mode='r') as store:
    df = store.get('selected_events')

mass_col = 'lens_mass' if 'lens_mass' in df.columns else 'lens_total_mass'
all_planet_masses = []
for n in range(3):
    q_col = f'planet_{n}_q'
    if q_col in df.columns:
        masses = df[q_col] * df[mass_col]
        all_planet_masses.append(masses.dropna())

planet_masses = pd.concat(all_planet_masses)

# Define a "too big" threshold (e.g., 13 Jupiter masses ~ 0.012 M_sun)
threshold = 0.012
too_big = planet_masses[planet_masses > threshold]

print(f"Total planet entries: {len(planet_masses)}")
print(f"Entries with mass > {threshold} M_sun: {len(too_big)}")
print(f"Fraction too big: {len(too_big)/len(planet_masses):.2%}")
print(f"Max mass found: {planet_masses.max():.2e} M_sun")
