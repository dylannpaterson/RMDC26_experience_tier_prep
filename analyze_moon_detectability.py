import pandas as pd
import numpy as np

hdf_path = 'data/RMDC26_Experienced_Data_out.hdf'
with pd.HDFStore(hdf_path, mode='r') as store:
    df = store.get('selected_events')

# Focus on the moon events (Planet 1 is a moon of Planet 0)
moon_events = df[
    (df['planet_0_q'] > 1e-5) &
    (df['planet_1_q'] < 1e-6)
].copy()

print(f"Analyzing {len(moon_events)} moon events...")

# For a moon to be detectable:
# 1. It should be close to the Einstein ring (s ~ 1)
# 2. The source should be small compared to the moon's influence (rho should be small)
# 3. The trajectory should pass near it (u0 should be small)

# Let's calculate the 'detectability' proxy
# A very rough rule of thumb: moon is detectable if its Einstein radius is comparable
# to the source size, or if the source passes very close.
# Moon Einstein radius theta_moon = sqrt(q_moon) * theta_E
# Normalized source radius rho = theta_source / theta_E
# Thus, moon is "point-like" if rho < sqrt(q_moon)

moon_events['sqrt_q1'] = np.sqrt(moon_events['planet_1_q'])
moon_events['rho_vs_sqrt_q'] = moon_events['rho'] / moon_events['sqrt_q1']

print("\n--- Moon Detectability Stats ---")
print(f"Mean rho: {moon_events['rho'].mean():.2e}")
print(f"Mean sqrt(q1): {moon_events['sqrt_q1'].mean():.2e}")
print(f"Mean rho / sqrt(q1): {moon_events['rho_vs_sqrt_q'].mean():.2f}")

# Count how many have rho < sqrt(q1) (potentially detectable as a point-like lens)
detectable_point = moon_events[moon_events['rho'] < moon_events['sqrt_q1']]
print(f"Number of moons where rho < sqrt(q1): {len(detectable_point)}")

# Check separation s0 for these moons
print(f"Planet 1 s0 range: {moon_events['planet_1_s0'].min():.2e} to {moon_events['planet_1_s0'].max():.2e}")
print(f"Fraction of moons with 0.8 < s0 < 1.2: {len(moon_events[(moon_events['planet_1_s0'] > 0.8) & (moon_events['planet_1_s0'] < 1.2)]) / len(moon_events):.2%}")
