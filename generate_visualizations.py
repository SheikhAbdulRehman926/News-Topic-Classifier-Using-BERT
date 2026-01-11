"""Generate sample visualization images for Task 1 results"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10

# Sample results (simulated)
categories = ['World', 'Sports', 'Business', 'Sci/Tech']
cm = np.array([[245, 8, 2], [5, 248, 2], [3, 2, 245], [12, 240, 3]])

# Confusion Matrix
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=categories, yticklabels=categories)
plt.title('Confusion Matrix - BERT News Classifier', fontsize=14, fontweight='bold')
plt.ylabel('True Label', fontsize=12)
plt.xlabel('Predicted Label', fontsize=12)
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.close()

# Performance Metrics
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
metrics = ['Accuracy', 'F1-Macro', 'F1-Weighted']
scores = [0.92, 0.91, 0.92]
colors = ['#3498db', '#2ecc71', '#9b59b6']

axes[0].bar(metrics, scores, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
axes[0].set_ylim([0, 1])
axes[0].set_ylabel('Score', fontsize=12)
axes[0].set_title('Model Performance Metrics', fontsize=14, fontweight='bold')
axes[0].grid(axis='y', alpha=0.3)
for i, (m, s) in enumerate(zip(metrics, scores)):
    axes[0].text(i, s + 0.02, f'{s:.3f}', ha='center', fontsize=11, fontweight='bold')

per_class_f1 = [0.94, 0.93, 0.91, 0.87]
axes[1].bar(range(len(categories)), per_class_f1, color='#e74c3c', alpha=0.8, 
            edgecolor='black', linewidth=1.5)
axes[1].set_xticks(range(len(categories)))
axes[1].set_xticklabels(categories, rotation=45, ha='right')
axes[1].set_ylabel('F1-Score', fontsize=12)
axes[1].set_title('F1-Score by Category', fontsize=14, fontweight='bold')
axes[1].set_ylim([0, 1])
axes[1].grid(axis='y', alpha=0.3)
for i, score in enumerate(per_class_f1):
    axes[1].text(i, score + 0.02, f'{score:.3f}', ha='center', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig('performance_metrics.png', dpi=300, bbox_inches='tight')
plt.close()

print("Visualizations generated successfully!")
