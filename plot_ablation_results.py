# plot_ablation_results.py
import os
import numpy as np
import matplotlib.pyplot as plt

def main():
    out_dir = "artifacts"
    os.makedirs(out_dir, exist_ok=True)

    # 1. The Exact Metrics (Converted to Percentages for scaling)
    metrics = ['AUC', 'Accuracy', 'EER\n(Lower is Better)']
    
    clean_scores = [99.79, 94.84, 2.09]
    noisy_scores = [85.91, 61.43, 21.16]
    rescued_scores = [89.22, 80.35, 21.19]

    # 2. Set up the bar positions
    x = np.arange(len(metrics))
    width = 0.25  # Width of the bars

    # 3. Create the plot
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Plotting the grouped bars
    rects1 = ax.bar(x - width, clean_scores, width, label='Clean Audio (Baseline)', color='#2ca02c', alpha=0.85, edgecolor='white')
    rects2 = ax.bar(x, noisy_scores, width, label='10dB AWGN (No Denoiser)', color='#d62728', alpha=0.85, edgecolor='white')
    rects3 = ax.bar(x + width, rescued_scores, width, label='10dB AWGN (With QDC)', color='#1f77b4', alpha=0.85, edgecolor='white')

    # 4. Formatting the Graph
    ax.set_ylabel('Score (%)', fontsize=12, fontweight='bold')
    ax.set_title('Quantum Denoiser (QDC) Ablation Study under 10dB AWGN', fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=12, fontweight='bold')
    
    # Move legend outside or to a clean spot
    ax.legend(loc='upper right', fontsize=11, framealpha=0.9)
    ax.set_ylim([0, 115]) # Extra room for top labels
    ax.grid(axis='y', linestyle='--', alpha=0.4)

    # 5. Add exact value labels on top of the bars
    def autolabel(rects):
        """Attach a text label above each bar, displaying its height."""
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.2f}%',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),  # 3 points vertical offset
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=10, fontweight='bold')

    autolabel(rects1)
    autolabel(rects2)
    autolabel(rects3)

    # 6. Save the Output
    plt.tight_layout()
    save_path = os.path.join(out_dir, "journal_ablation_results.png")
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Ablation study graph successfully saved to '{save_path}'!")

if __name__ == "__main__":
    main()