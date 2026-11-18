import pandas as pd
import numpy as np

hdf_path = 'data/RMDC26_Experienced_Data_out.hdf'
with pd.HDFStore(hdf_path, mode='r') as store:
    df = store.get('selected_events')

# Focus on moon events (Planet 1 is moon of Planet 0)
moon_events = df[
    (df['planet_0_q'] > 1e-5) &
    (df['planet_1_q'] < 1e-6)
].copy()

# Calculate key detectability metrics
moon_events['sqrt_q1'] = np.sqrt(moon_events['planet_1_q'])
moon_events['rho_ratio'] = moon_events['rho'] / moon_events['sqrt_q1']
moon_events['s_dist'] = np.abs(moon_events['planet_1_s0'] - 1.0)

# Score: Lower is better.
# We weight rho_ratio more heavily because it's the primary 'killer' of moon signals.
moon_events['detectability_score'] = moon_events['rho_ratio'] * (1 + moon_events['s_dist'])

# Sort by score
top_moons = moon_events.sort_values('detectability_score').head(5)

print("Top 5 Most Detectable Moons:")
cols_to_show = ['event_id', 'planet_1_q', 'rho', 'rho_ratio', 'planet_1_s0', 's_dist', 'detectability_score', 'u0lens1']
print(top_moons[cols_to_show])
