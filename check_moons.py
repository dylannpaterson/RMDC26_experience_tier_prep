import pandas as pd

hdf_path = 'data/RMDC26_Experienced_Data_out.hdf'
with pd.HDFStore(hdf_path, mode='r') as store:
    df = store.get('selected_events')

# Define "moon-like" q threshold (e.g., < 1e-6)
moon_threshold = 1e-6

# Filter events where any planet has q < moon_threshold
moon_events = df[
    (df['planet_0_q'] < moon_threshold) |
    (df['planet_1_q'] < moon_threshold) |
    (df['planet_2_q'] < moon_threshold)
].copy()

print(f"Number of events with at least one q < {moon_threshold}: {len(moon_events)}")

if not moon_events.empty:
    # Look at the distribution of q values for these events
    print("\nDetailed view of moon-like events (first 10):")
    cols = ['event_id', 'planet_0_q', 'planet_1_q', 'planet_2_q']
    # Use .get() for columns to avoid KeyError if some are missing
    existing_cols = [c for c in cols if c in moon_events.columns]
    print(moon_events[existing_cols].head(10))

    # Analyze if small q's appear as secondary planets
    # (e.g., Planet 0 is a planet, Planet 1 is a moon)
    if 'planet_0_q' in df.columns and 'planet_1_q' in df.columns:
        # Case: Planet 1 is the moon, Planet 0 is the planet
        moons_of_planets = moon_events[
            (moon_events['planet_0_q'] > 1e-5) &
            (moon_events['planet_1_q'] < moon_threshold)
        ]
        print(f"\nEvents where Planet 1 is a moon of Planet 0: {len(moons_of_planets)}")
