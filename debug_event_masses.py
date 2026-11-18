import pandas as pd

hdf_path = 'data/RMDC26_Experienced_Data_out.hdf'
with pd.HDFStore(hdf_path, mode='r') as store:
    df = store.get('selected_events')

# Find the row for the event with the huge planet
target_event = 'RMDC26_001308'
row = df[df['event_name'] == target_event]

if row.empty:
    print(f"Event {target_event} not found.")
else:
    row = row.iloc[0]
    print(f"Analysis for Event: {target_event}")

    # List all columns containing 'q' or 'mass'
    q_cols = [c for c in df.columns if 'q' in c.lower()]
    mass_cols = [c for c in df.columns if 'mass' in c.lower()]

    print("\n--- Mass Ratio (q) Columns ---")
    for c in q_cols:
        print(f"{c}: {row[c]}")

    print("\n--- Mass Columns ---")
    for c in mass_cols:
        print(f"{c}: {row[c]}")
