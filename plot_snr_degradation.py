import os
import matplotlib.pyplot as plt
import numpy as np

def main():

    out_dir = "figures"
    os.makedirs(out_dir, exist_ok=True)


    snr_labels = ['0dB', '5dB', '10dB', '20dB', 'Clean']
    x = np.arange(len(snr_labels))


    eer_scores = [36.02, 28.39, 21.16, 11.44, 2.09]  # Lower is better
    auc_scores = [0.6715, 0.7716, 0.8591, 0.9550, 0.9979] # Higher is better


    fig, ax1 = plt.subplots(figsize=(9, 6))


    color1 = '#d62728'
    ax1.set_xlabel('Signal-to-Noise Ratio (AWGN)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Equal Error Rate (EER %)', color=color1, fontsize=12, fontweight='bold')
    line1 = ax1.plot(x, eer_scores, color=color1, marker='o', linestyle='dashed', linewidth=2.5, markersize=8, label='EER (%)')
    ax1.tick_params(axis='y', labelcolor=color1)
    ax1.set_xticks(x)
    ax1.set_xticklabels(snr_labels, fontsize=11, fontweight='bold')
    ax1.set_ylim([0, 45])
    ax1.grid(True, linestyle='--', alpha=0.4)


    ax2 = ax1.twinx()
    

    color2 = '#1f77b4'
    ax2.set_ylabel('Area Under Curve (AUC)', color=color2, fontsize=12, fontweight='bold')
    line2 = ax2.plot(x, auc_scores, color=color2, marker='s', linestyle='solid', linewidth=2.5, markersize=8, label='AUC')
    ax2.tick_params(axis='y', labelcolor=color2)
    ax2.set_ylim([0.5, 1.05])


    plt.title('Classical Backbone Degradation across SNR Levels', fontsize=14, fontweight='bold', pad=15)
    
    lines = line1 + line2
    labels = [l.get_label() for l in lines]

    ax1.legend(lines, labels, loc='center left', fontsize=11, framealpha=0.9)


    for i, txt in enumerate(eer_scores):
        ax1.annotate(f"{txt:.2f}%", (x[i], eer_scores[i]), textcoords="offset points", xytext=(0, 10), ha='center', fontsize=10, color=color1, fontweight='bold')
        
    for i, txt in enumerate(auc_scores):
        ax2.annotate(f"{txt:.4f}", (x[i], auc_scores[i]), textcoords="offset points", xytext=(0, -15), ha='center', fontsize=10, color=color2, fontweight='bold')


    plt.tight_layout()
    save_path = os.path.join(out_dir, "snr_degradation_curve.png")
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"SNR degradation line graph successfully saved to '{save_path}'!")

if __name__ == "__main__":
    main()