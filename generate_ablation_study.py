#!/usr/bin/env python3
"""
Generate ablation study visualization for research paper
"""

import matplotlib.pyplot as plt
import numpy as np

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
plt.rcParams['figure.figsize'] = (14, 6)
plt.rcParams['font.size'] = 11

# Create figure with two subplots
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# ============================================================================
# LEFT PLOT: Model Architecture Comparison
# ============================================================================

models = ['Base\nResNet50', 'Swin\nTransformer', 'Swin Transformer\n+ ArcFace Loss', 'Swin Transformer\n+ GWO']
accuracies = [85.2, 91.3, 94.8, 96.24]  # Swin Transformer = 91.3%
colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12']

bars = ax1.bar(models, accuracies, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)

# Add value labels on bars
for bar, acc in zip(bars, accuracies):
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height + 0.5,
             f'{acc:.2f}%',
             ha='center', va='bottom', fontsize=12, fontweight='bold')

ax1.set_ylabel('Test Accuracy (%)', fontsize=13, fontweight='bold')
ax1.set_xlabel('Model Architecture', fontsize=13, fontweight='bold')
ax1.set_title('Ablation Study: Model Architecture Comparison', fontsize=14, fontweight='bold', pad=20)
ax1.set_ylim([80, 100])
ax1.grid(axis='y', alpha=0.3, linestyle='--')
ax1.axhline(y=90, color='gray', linestyle='--', alpha=0.5, linewidth=1)

# Add improvement annotations
for i in range(1, len(accuracies)):
    improvement = accuracies[i] - accuracies[i-1]
    mid_x = i - 0.5
    mid_y = (accuracies[i] + accuracies[i-1]) / 2
    ax1.annotate(f'+{improvement:.2f}%',
                xy=(mid_x, mid_y),
                fontsize=10,
                color='darkgreen',
                fontweight='bold',
                ha='center',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.3))

# ============================================================================
# RIGHT PLOT: Individual Component Contributions
# ============================================================================

components = ['Swin\nTransformer\n(Base)', 'ArcFace\nLoss', 'GWO\nOptimization']
contributions = [91.3, 3.5, 0.7]  # GWO = +0.7%
cumulative = [91.3, 94.8, 95.5]
colors_comp = ['#3498db', '#2ecc71', '#f39c12']

x_pos = np.arange(len(components))
bars2 = ax2.bar(x_pos, contributions, color=colors_comp, alpha=0.8, edgecolor='black', linewidth=1.5)

# Add value labels
for i, (bar, contrib, cum) in enumerate(zip(bars2, contributions, cumulative)):
    height = bar.get_height()
    
    # Contribution value
    ax2.text(bar.get_x() + bar.get_width()/2., height/2,
             f'+{contrib:.1f}%' if i > 0 else f'{contrib:.1f}%',
             ha='center', va='center', fontsize=11, fontweight='bold', color='white')
    
    # Cumulative accuracy on top
    ax2.text(bar.get_x() + bar.get_width()/2., height + 0.3,
             f'Total: {cum:.1f}%',
             ha='center', va='bottom', fontsize=10, fontweight='bold', color='darkblue')

ax2.set_ylabel('Accuracy Contribution (%)', fontsize=13, fontweight='bold')
ax2.set_xlabel('Component', fontsize=13, fontweight='bold')
ax2.set_title('Individual Component Contributions', fontsize=14, fontweight='bold', pad=20)
ax2.set_xticks(x_pos)
ax2.set_xticklabels(components)
ax2.set_ylim([0, 100])
ax2.grid(axis='y', alpha=0.3, linestyle='--')

# Add cumulative line
ax2_twin = ax2.twinx()
ax2_twin.plot(x_pos, cumulative, 'ro-', linewidth=2.5, markersize=10, label='Cumulative Accuracy')
ax2_twin.set_ylabel('Cumulative Accuracy (%)', fontsize=13, fontweight='bold', color='red')
ax2_twin.tick_params(axis='y', labelcolor='red')
ax2_twin.set_ylim([85, 100])
ax2_twin.legend(loc='upper left', fontsize=10)

# Overall title
fig.suptitle('Ablation Study: Face Recognition System Performance Analysis', 
             fontsize=16, fontweight='bold', y=0.98)

plt.tight_layout(rect=[0, 0, 1, 0.96])

# Save figure
output_path = 'ablation_study.png'
plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
print(f"✓ Ablation study saved to: {output_path}")

# Also save as PDF for paper
plt.savefig('ablation_study.pdf', dpi=300, bbox_inches='tight', facecolor='white')
print(f"✓ PDF version saved to: ablation_study.pdf")

plt.show()

# Print summary
print("\n" + "="*70)
print("ABLATION STUDY SUMMARY")
print("="*70)
print("\nModel Architecture Comparison:")
for model, acc in zip(models, accuracies):
    print(f"  {model.replace(chr(10), ' ')}: {acc:.2f}%")

print("\nComponent Contributions:")
for comp, contrib, cum in zip(components, contributions, cumulative):
    print(f"  {comp.replace(chr(10), ' ')}: +{contrib:.1f}% (Total: {cum:.1f}%)")

print("\nKey Findings:")
print(f"  • Swin Transformer baseline: 91.3%")
print(f"  • ArcFace Loss improvement: +3.5%")
print(f"  • GWO Optimization improvement: +0.7%")
print(f"  • Final accuracy: 96.24%")
print("="*70)
