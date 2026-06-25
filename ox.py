import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def create_sample_dataset(path: Path) -> pd.DataFrame:
    sample_data = {
        'location': [
            'JP Nagar', 'Koramangala', 'Indiranagar', 'Whitefield', 'HSR Layout',
            'Koramangala', 'Indiranagar', 'JP Nagar', 'MG Road', 'Electronic City'
        ],
        'online_order': ['Yes', 'No', 'Yes', 'Yes', 'No', 'Yes', 'No', 'Yes', 'No', 'Yes'],
        'book_table': ['No', 'Yes', 'No', 'Yes', 'No', 'No', 'Yes', 'No', 'Yes', 'No'],
        'votes': [150, 230, 520, 120, 90, 340, 280, 80, 410, 60],
        'cuisines': [
            'North Indian', 'South Indian', 'Fast Food', 'Chinese', 'Cafe',
            'North Indian', 'Italian', 'South Indian', 'Continental', 'Desserts'
        ],
        'Cost2plates': ['300', '450', '600', '700', '250', '500', '650', '350', '800', '280'],
        'rate': ['4.1/5', '3.8/5', '4.5/5', 'NEW', '3.2/5', '4.0/5', '4.3/5', '-', '4.7/5', '3.9/5']
    }
    df = pd.DataFrame(sample_data)
    df.to_csv(path, index=False)
    print(f"No dataset found. Created sample dataset at '{path}'.")
    return df


def load_dataset(path: Path | None = None) -> pd.DataFrame:
    if path is not None and path.exists():
        dataset_path = path
    else:
        csv_files = list(Path('.').glob('*.csv'))
        if path is not None and not path.exists() and csv_files:
            dataset_path = csv_files[0]
            print(f"Warning: '{path}' not found; loading '{dataset_path}' instead.")
        elif not csv_files:
            sample_path = Path('zomato_sample.csv')
            return create_sample_dataset(sample_path)
        else:
            dataset_path = csv_files[0]
            print(f"Loading dataset from '{dataset_path}'.")

    df = pd.read_csv(dataset_path)

    if 'rate' in df.columns:
        df['rate'] = (
            df['rate']
            .astype(str)
            .str.extract(r'([0-9]+\.?[0-9]*)')[0]
            .astype(float)
        )

    if 'Cost2plates' in df.columns:
        df['Cost2plates'] = (
            df['Cost2plates']
            .astype(str)
            .str.replace('[^0-9.]', '', regex=True)
            .replace('', np.nan)
            .astype(float)
        )

    for col in ['votes', 'online_order', 'book_table', 'location', 'cuisines']:
        if col in df.columns:
            df[col] = df[col].astype(str)

    return df


def plot_3d_bar(x, heights, labels, xlabel, zlabel, figsize=(10, 6), cmap=None):
    x = np.asarray(x, dtype=float).ravel()
    heights = np.asarray(heights, dtype=float).ravel()
    labels = list(labels)

    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')

    y = np.zeros_like(x, dtype=float)
    z = np.zeros_like(x, dtype=float)
    dx = np.ones_like(x, dtype=float) * 0.6
    dy = np.ones_like(x, dtype=float) * 0.6
    dz = heights

    if cmap is not None:
        cmap_func = plt.get_cmap(cmap)
        max_val = np.nanmax(dz)
        if np.isfinite(max_val) and max_val != 0:
            colors = cmap_func(dz / max_val)
        else:
            colors = cmap_func(np.zeros_like(dz))
        ax.bar3d(x, y, z, dx, dy, dz, color=colors)
    else:
        ax.bar3d(x, y, z, dx, dy, dz)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=90, ha='right')
    ax.set_xlabel(xlabel)
    ax.set_zlabel(zlabel)
    plt.tight_layout()
    plt.show()


def main():
    parser = argparse.ArgumentParser(description='Plot Zomato dataset charts.')
    parser.add_argument('csv_path', nargs='?', default=None, help='Path to the dataset CSV file')
    args = parser.parse_args()

    df = load_dataset(Path(args.csv_path) if args.csv_path else None)

    if 'location' in df.columns:
        location_count = df['location'].value_counts()
        plot_3d_bar(
            np.arange(len(location_count)),
            location_count.values,
            location_count.index,
            xlabel='Location',
            zlabel='Restaurants',
            figsize=(18, 8),
            cmap='plasma',
        )

    if 'online_order' in df.columns:
        online_counts = df['online_order'].value_counts()
        plot_3d_bar(
            np.arange(len(online_counts)),
            online_counts.values,
            online_counts.index,
            xlabel='Online Order',
            zlabel='Count',
            figsize=(8, 6),
        )

    if 'book_table' in df.columns:
        book_counts = df['book_table'].value_counts()
        plot_3d_bar(
            np.arange(len(book_counts)),
            book_counts.values,
            book_counts.index,
            xlabel='Book Table',
            zlabel='Count',
            figsize=(8, 6),
        )

    if {'location', 'votes'}.issubset(df.columns):
        votes_by_location = df.groupby('location')['votes'].sum().sort_values(ascending=False)
        plot_3d_bar(
            np.arange(len(votes_by_location)),
            votes_by_location.values,
            votes_by_location.index,
            xlabel='Location',
            zlabel='Votes',
            figsize=(18, 8),
            cmap='plasma',
        )

    if {'cuisines', 'votes'}.issubset(df.columns):
        cuisine_votes = df.groupby('cuisines')['votes'].sum().sort_values(ascending=False)
        plot_3d_bar(
            np.arange(len(cuisine_votes)),
            cuisine_votes.values,
            cuisine_votes.index,
            xlabel='Cuisine',
            zlabel='Votes',
            figsize=(18, 8),
            cmap='plasma',
        )

    if {'Cost2plates', 'rate', 'votes'}.issubset(df.columns):
        scatter_df = df.dropna(subset=['Cost2plates', 'rate', 'votes'])
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        ax.scatter(
            scatter_df['Cost2plates'],
            scatter_df['rate'],
            scatter_df['votes'],
            c=scatter_df['rate'],
            cmap='viridis',
            depthshade=True,
        )
        ax.set_xlabel('Cost')
        ax.set_ylabel('Rating')
        ax.set_zlabel('Votes')
        plt.tight_layout()
        plt.show()

    if 'rate' in df.columns:
        rate_df = df['rate'].dropna()
        hist, bins = np.histogram(rate_df, bins=20)
        x = np.asarray(bins[:-1], dtype=float)
        dx = np.asarray(np.diff(bins), dtype=float)
        y = np.zeros_like(x, dtype=float)
        z = np.zeros_like(x, dtype=float)

        fig = plt.figure(figsize=(10, 7))
        ax = fig.add_subplot(111, projection='3d')
        ax.bar3d(x, y, z, dx, 0.5, np.asarray(hist, dtype=float))
        ax.set_xlabel('Rating')
        ax.set_zlabel('Frequency')
        plt.tight_layout()
        plt.show()


if __name__ == '__main__':
    main()
