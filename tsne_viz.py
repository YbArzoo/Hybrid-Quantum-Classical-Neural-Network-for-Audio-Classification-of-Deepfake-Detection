# tsne_viz.py
import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk-file", required=True, help="Path to the Z (features) chunk .npy file")
    parser.add_argument("--label-file", required=True, help="Path to the y (labels) chunk .npy file")
    parser.add_argument("--out-dir", default="artifacts", help="Where to save the plot")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print(f"Loading features from {args.chunk_file}...")
    Z = np.load(args.chunk_file)
    y = np.load(args.label_file)

    # t-SNE is highly computationally expensive.
    # We randomly sample 5,000 points to keep the plot clean and execution fast.
    n_samples = min(5000, len(Z))
    print(f"Applying t-SNE to {n_samples} samples. This might take a minute or two...")
    
    np.random.seed(42)
    idx = np.random.choice(len(Z), n_samples, replace=False)
    Z_sub = Z[idx]
    y_sub = y[idx]

    # Initialize and fit t-SNE
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    Z_2d = tsne.fit_transform(Z_sub)

    print("Plotting results...")
    plt.figure(figsize=(10, 8))
    
    # Plot Bonafide (0) in blue
    plt.scatter(Z_2d[y_sub == 0, 0], Z_2d[y_sub == 0, 1], 
                c='#1f77b4', label='Bonafide (Real Human)', alpha=0.6, edgecolors='w', s=40)
    
    # Plot Spoof (1) in red
    plt.scatter(Z_2d[y_sub == 1, 0], Z_2d[y_sub == 1, 1], 
                c='#d62728', label='Spoof (Deepfake)', alpha=0.6, edgecolors='w', s=40)

    plt.title('t-SNE Visualization of 128-D Classical Features', fontsize=16, fontweight='bold')
    plt.xlabel('t-SNE Dimension 1', fontsize=12)
    plt.ylabel('t-SNE Dimension 2', fontsize=12)
    plt.legend(loc='best', fontsize=12)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    
    out_path = os.path.join(args.out_dir, "tsne_classical_features.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    
    print(f"t-SNE plot successfully saved to {out_path}!")

if __name__ == "__main__":
    main()