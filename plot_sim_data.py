import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
import os
import numpy as np

def plot_sim_data(hdf_path, output_dir='plots'):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    print(f"Loading data from {hdf_path}...")
    with pd.HDFStore(hdf_path, mode='r') as store:
        df = store.get('selected_events')

    sns.set_theme(style="whitegrid")

    # 1. s vs q plot (handling multiple planets)
    planet_pairs = [('planet_0_s0', 'planet_0_q'), ('planet_1_s0', 'planet_1_q'), ('planet_2_s0', 'planet_2_q')]
    all_planets_data = []

    for s_col, q_col in planet_pairs:
        if s_col in df.columns and q_col in df.columns:
            # Create a subset with only the relevant columns and drop NaNs
            subset = df[[s_col, q_col]].dropna()
            subset.columns = ['s', 'q']
            all_planets_data.append(subset)

    if all_planets_data:
        combined_planets = pd.concat(all_planets_data, ignore_index=True)
        plt.figure(figsize=(8, 6))
        sns.scatterplot(data=combined_planets, x='s', y='q', alpha=0.3, s=20)
        plt.xscale('log')
        plt.yscale('log')
        plt.title('Projected Separation (s0) vs Mass Ratio (q) - All Planets')
        plt.xlabel(r'$s_0$ (Normalized Separation at $t_0$)')
        plt.ylabel(r'$q$ (Mass Ratio)')
        plt.savefig(os.path.join(output_dir, 's_vs_q.png'))
        plt.close()
        print(f"Saved s_vs_q.png (using {len(combined_planets)} planet entries)")

        # 1a. s0 distribution plot
        plt.figure(figsize=(8, 6))
        log_s = np.log10(combined_planets['s'])
        sns.histplot(log_s, kde=True, color='teal')
        plt.title('Planet Projected Separation ($s_0$) Distribution')
        plt.xlabel(r'$s_0$ (Normalized Separation at $t_0$)')
        plt.ylabel('Count')
        plt.gca().xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, pos: f'{10**x:g}'))
        plt.savefig(os.path.join(output_dir, 's0_dist.png'))
        plt.close()
        print("Saved s0_dist.png")

        # 1b. q distribution plot
        plt.figure(figsize=(8, 6))
        log_q = np.log10(combined_planets['q'])
        sns.histplot(log_q, kde=True, color='darkorange')
        plt.title('Planet Mass Ratio ($q$) Distribution')
        plt.xlabel(r'$q$ (Mass Ratio)')
        plt.ylabel('Count')
        plt.gca().xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, pos: f'{10**x:g}'))
        plt.savefig(os.path.join(output_dir, 'q_dist.png'))
        plt.close()
        print("Saved q_dist.png")

    # 2. Lens Mass Distribution
    mass_col = 'lens_mass' if 'lens_mass' in df.columns else 'lens_total_mass'
    if mass_col in df.columns:
        plt.figure(figsize=(8, 6))
        data = df[mass_col].dropna()
        if not data.empty:
            log_data = np.log10(data)
            sns.histplot(log_data, kde=True, color='blue')
            plt.title(f'Lens Mass Distribution ({mass_col})')
            plt.xlabel('Mass ($M_\odot$)')
            plt.ylabel('Count')
            # Format ticks to be linear values (10^x)
            plt.gca().xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, pos: f'{10**x:g}'))
            plt.savefig(os.path.join(output_dir, 'lens_mass_dist.png'))
        plt.close()
        print("Saved lens_mass_dist.png")

    # 3. Lens Distance Distribution
    if 'lens_dist' in df.columns:
        plt.figure(figsize=(8, 6))
        data = df['lens_dist'].dropna()
        if not data.empty:
            log_data = np.log10(data)
            sns.histplot(log_data, kde=True, color='green')
            plt.title('Lens Distance Distribution')
            plt.xlabel('Distance (kpc)')
            plt.ylabel('Count')
            # Format ticks to be linear values (10^x)
            plt.gca().xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, pos: f'{10**x:g}'))
            plt.savefig(os.path.join(output_dir, 'lens_dist_dist.png'))
        plt.close()
        print("Saved lens_dist_dist.png")

    # 4. CMD of Sources (J vs J-K)
    j_col = 'source_combined_2mass_j'
    k_col = 'source_combined_2mass_ks'
    if j_col in df.columns and k_col in df.columns:
        plt.figure(figsize=(8, 8))
        # Color is J - K
        color = df[j_col] - df[k_col]
        sns.scatterplot(data=df, x=df[j_col] - df[k_col], y=df[j_col], hue=color, palette='viridis', alpha=0.6)
        plt.title('Source CMD (J vs J-K)')
        plt.xlabel('J - Ks')
        plt.ylabel('J magnitude')
        plt.gca().invert_yaxis() # Magnitudes are inverted
        plt.savefig(os.path.join(output_dir, 'source_cmd.png'))
        plt.close()
        print("Saved source_cmd.png")

    # 5. Baseline Magnitude Distribution (using source_combined_w146 for Roman F146)
    mag_col = 'source_combined_w146'
    if mag_col in df.columns:
        plt.figure(figsize=(8, 6))
        sns.histplot(df[mag_col].dropna(), bins=30, kde=True, color='purple')
        plt.title(f'Source Baseline Magnitude Distribution ({mag_col})')
        plt.xlabel('Baseline Magnitude')
        plt.ylabel('Count')
        plt.savefig(os.path.join(output_dir, 'baseline_mag_dist.png'))
        plt.close()
        print("Saved baseline_mag_dist.png")

    # 6. Planet Mass Distribution
    if mass_col in df.columns:
        all_planet_masses = []
        # Filter out binary star systems (lens_is_binary == 1)
        df_single_star = df[df['lens_is_binary'] != 1]

        for n in range(3):
            q_col = f'planet_{n}_q'
            if q_col in df_single_star.columns:
                # Further filter for true planets (q < 0.06) to avoid stellar companions
                planet_mask = df_single_star[q_col] < 0.06
                masses = df_single_star.loc[planet_mask, q_col] * df_single_star.loc[planet_mask, mass_col]
                all_planet_masses.append(masses.dropna())

        if all_planet_masses:
            planet_masses = pd.concat(all_planet_masses)
            plt.figure(figsize=(8, 6))
            if not planet_masses.empty:
                log_data = np.log10(planet_masses)
                sns.histplot(log_data, kde=True, color='orange')
                plt.title('Planet Mass Distribution (Single Star, q < 0.06)')
                plt.xlabel('Planet Mass ($M_\odot$)')
                plt.ylabel('Count')
                # Format ticks to be linear values (10^x)
                plt.gca().xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, pos: f'{10**x:g}'))
                plt.savefig(os.path.join(output_dir, 'planet_mass_dist.png'))
            plt.close()
            print("Saved planet_mass_dist.png")

if __name__ == "__main__":
    plot_sim_data('data/RMDC26_Experienced_Data_out.hdf')
