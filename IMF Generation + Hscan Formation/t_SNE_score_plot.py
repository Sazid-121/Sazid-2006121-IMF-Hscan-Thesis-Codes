import matplotlib.pyplot as plt
import numpy as np

# Data
folds = ["Fold-1", "Fold-2", "Fold-3", "Fold-4", "Fold-5"]
hscan = [80, 77.5, 77.5, 72.5, 82.5]
imf_1_3_5 = [92.5, 87.5, 75, 72.5, 80]
comp_1_3_5 = [85, 82.5, 82.5, 67.5, 77.5]


# Plotting
fig, ax = plt.subplots(figsize=(8, 6))

# Bar width
bar_width = 0.2
index = np.arange(len(folds))

# Bar plot for Hscan, IMF 1_3_5, and COMP 1_3_5
ax.bar(index, hscan, bar_width, label='Hscan', color='blue', alpha=0.7)
ax.bar(index + bar_width, imf_1_3_5, bar_width, label='IMF 1_3_5', color='orange', alpha=0.7)
ax.bar(index + 2 * bar_width, comp_1_3_5, bar_width, label='COMP 1_3_5', color='green', alpha=0.7)

# Adding the ticks based on wins/losses or draws
for i in range(len(folds)):
    # Get the highest values
    max_value = max(hscan[i], imf_1_3_5[i], comp_1_3_5[i])

    # Check if IMF1_3_5 is the highest or jointly highest
    if imf_1_3_5[i] == max_value:
        # Draw if it's the same as another highest value
        if (imf_1_3_5[i] == hscan[i] and imf_1_3_5[i] == comp_1_3_5[i]):
            ax.text(index[i] + bar_width, max(hscan[i], imf_1_3_5[i], comp_1_3_5[i]) + 1, '➖', ha='center',
                    color='blue', fontsize=20)
        else:
            ax.text(index[i] + bar_width, max(hscan[i], imf_1_3_5[i], comp_1_3_5[i]) + 1, '✓', ha='center',
                    color='green', fontsize=20)
    else:
        # IMF1_3_5 loses to the other models
        ax.text(index[i] + bar_width, max(hscan[i], imf_1_3_5[i], comp_1_3_5[i]) + 1, '✘', ha='center', color='red',
                fontsize=20)

# Labels and title
ax.set_xlabel('Folds', fontsize=12)
ax.set_ylabel('SVM score 64D(%)', fontsize=12)
ax.set_title('64D t-SNE SVM score Comparison for Hscan, IMF 1_3_5, and COMP 1_3_5', fontsize=14)
ax.set_xticks(index + bar_width)
ax.set_xticklabels(folds, fontsize=12)
ax.legend()

# Show plot
plt.tight_layout()
plt.show()
