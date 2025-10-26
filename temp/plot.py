import matplotlib.pyplot as plt
import numpy as np

# Best validation accuracies
strategies = ['Early', 'Mid', 'Late', 'Asym']
non_contrastive = [0.7441, 0.7447, 0.7547, 0.7429]
contrastive = [0.7459, 0.7588, 0.7524, 0.7512]

x = np.arange(len(strategies))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 6))

bars1 = ax.bar(x - width/2, non_contrastive, width, label='Non-Contrastive',
               color='#6BA3D0', edgecolor='black', linewidth=1)
bars2 = ax.bar(x + width/2, contrastive, width, label='Contrastive',
               color='#E87461', edgecolor='black', linewidth=1)

# Add value labels on bars
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}',
                ha='center', va='bottom', fontsize=10, fontweight='bold')

ax.set_ylabel('Best Validation Accuracy', fontsize=12)
ax.set_xlabel('Architecture', fontsize=12)
ax.set_title('Performance Comparison', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(strategies)
ax.legend(fontsize=11)
ax.set_ylim(0.70, 0.77)
ax.grid(axis='y', alpha=0.3, linestyle='--')

plt.tight_layout()
plt.savefig('comparison.png', dpi=300, bbox_inches='tight')
plt.show()