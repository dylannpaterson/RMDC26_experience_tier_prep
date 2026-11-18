import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
import os
import numpy as np

def run_sanity_checks(hdf_path, output_dir='plots/sanity'):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    print(f"Loading data from {hdf_path}...")
    with pd.HDFStore(hdf_path, mode='r') as store:
        df = store.get('selected_events')

    sns.set_theme(style="whitegrid")

    # 1. Impact Parameter (u0) Distribution
    if 'u0lens1' in df.columns:
        plt.figure(figsize=(8, 6))
        sns.histplot(df['u0lens1'].dropna(), bins=30, kde=True, color='teal')
        plt.title('Distribution of Impact Parameter (u0)')
        plt.xlabel('u0 (units of theta_E)')
        plt.ylabel('Count')
        plt.savefig(os.path.join(output_dir, 'u0_dist.png'))
        plt.close()
        print("Saved u0_dist.png")

    # 2. Einstein Radius (theta_E) Distribution
    if 'thetae' in df.columns:
        plt.figure(figsize=(8, 6))
        data = df['thetae'].dropna()
        if not data.empty:
            log_data = np.log10(data)
            sns.histplot(log_data, kde=True, color='darkblue')
            plt.title('Distribution of Einstein Radius (theta_E)')
            plt.xlabel('theta_E (mas)')
            plt.ylabel('Count')
            # Format ticks to be linear values (10^x)
            plt.gca().xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, pos: f'{10**x:g}'))
            plt.savefig(os.path.join(output_dir, 'thetae_dist.png'))
        plt.close()
        print("Saved thetae_dist.png")

    # 3. Normalized Source Radius (rho) Distribution
    if 'rho' in df.columns:
        plt.figure(figsize=(8, 6))
        data = df['rho'].dropna()
        if not data.empty:
            log_data = np.log10(data)
            sns.histplot(log_data, kde=True, color='magenta')
            plt.title('Distribution of Normalized Source Radius (rho)')
            plt.xlabel('rho (theta_source / theta_E)')
            plt.ylabel('Count')
            # Format ticks to be linear values (10^x)
            plt.gca().xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, pos: f'{10**x:g}'))
            plt.savefig(os.path.join(output_dir, 'rho_dist.png'))
        plt.close()
        print("Saved rho_dist.png")

    # 4. Lens Mass vs Lens Distance Correlation
    mass_col = 'lens_mass' if 'lens_mass' in df.columns else 'lens_total_mass'
    if mass_col in df.columns and 'lens_dist' in df.columns:
        plt.figure(figsize=(8, 6))
        sns.scatterplot(data=df, x='lens_dist', y=mass_col, alpha=0.4)
        plt.xscale('log')
        plt.yscale('log')
        plt.title('Lens Mass vs Lens Distance')
        plt.xlabel('Distance (kpc)')
        plt.ylabel('Mass (M_sun)')
        plt.savefig(os.path.join(output_dir, 'mass_vs_dist.png'))
        plt.close()
        print("Saved mass_vs_dist.png")

    # 5. theta_E vs Lens Mass
    if 'thetae' in df.columns and mass_col in df.columns:
        plt.figure(figsize=(8, 6))
        sns.scatterplot(data=df, x=mass_col, y='thetae', alpha=0.4)
        plt.xscale('log')
        plt.yscale('log')
        plt.title('theta_E vs Lens Mass')
        plt.xlabel('Mass (M_sun)')
        plt.ylabel('theta_E (mas)')
        plt.savefig(os.path.join(output_dir, 'thetae_vs_mass.png'))
        plt.close()
        print("Saved thetae_vs_mass.png")

    # 6. Source Distance Distribution
    if 'source_dist' in df.columns:
        plt.figure(figsize=(8, 6))
        sns.histplot(df['source_dist'].dropna(), bins=30, kde=True, color='brown')
        plt.title('Source Distance Distribution')
        plt.xlabel('Distance (kpc)')
        plt.ylabel('Count')
        plt.savefig(os.path.join(output_dir, 'source_dist_dist.png'))
        plt.close()
        print("Saved source_dist_dist.png")

    # 7. Alpha Distribution
    if 'alpha' in df.columns:
        plt.figure(figsize=(8, 6))
        sns.histplot(df['alpha'].dropna(), bins=30, kde=True, color='orange')
        plt.title('Distribution of Lens Axis Angle (alpha)')
        plt.xlabel('alpha (degrees)')
        plt.ylabel('Count')
        plt.savefig(os.path.join(output_dir, 'alpha_dist.png'))
        plt.close()
        print("Saved alpha_dist.png")

    # 8. Relative Proper Motion (murel_helio) Distribution
    if 'murel_helio' in df.columns:
        plt.figure(figsize=(8, 6))
        data = df['murel_helio'].dropna()
        if not data.empty:
            # Proper motion is usually plotted on log scale
            log_data = np.log10(data)
            sns.histplot(log_data, kde=True, color='slateblue')
            plt.title('Distribution of Relative Proper Motion (murel_helio)')
            plt.xlabel('mu_rel (log10 mas/yr)')
            plt.ylabel('Count')
            plt.gca().xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, pos: f'{10**x:g}'))
            plt.savefig(os.path.join(output_dir, 'murel_dist.png'))
        plt.close()
        print("Saved murel_dist.png")

    # 9. Proper Motion Components (Alpha and Delta)
    if 'murel_helio_alpha' in df.columns and 'murel_helio_delta' in df.columns:
        plt.figure(figsize=(8, 6))
        sns.scatterplot(data=df, x='murel_helio_alpha', y='murel_helio_delta', alpha=0.4)
        plt.title('Relative Proper Motion Components')
        plt.xlabel('mu_alpha (mas/yr)')
        plt.ylabel('mu_delta (mas/yr)')
        plt.savefig(os.path.join(output_dir, 'murel_components.png'))
        plt.close()
        print("Saved murel_components.png")

if __name__ == "__main__":
    run_sanity_checks('data/RMDC26_Experienced_Data_out.hdf')
