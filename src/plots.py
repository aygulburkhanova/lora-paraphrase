"""Pictures for the README."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')  # save to a file, do not open a window
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import confusion_matrix

BLUES = LinearSegmentedColormap.from_list('blues', ['#cce3fd', '#6aabf1', '#2370cd', '#0e3d7e'])
MEDIA = Path(__file__).parent.parent / 'media'


def save_confusion_plot(y_true, y_pred, title, filename):
    """Count the four types of answers and save the picture in media/."""
    y_true = list(y_true)
    counts = confusion_matrix(y_true, y_pred, labels=[0, 1])
    # the same color scale for every model tested on the same pairs
    top = counts.sum(axis=1).max()

    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    ax.imshow(counts, cmap=BLUES, vmin=0, vmax=top)

    for row in range(2):
        for col in range(2):
            n = counts[row, col]
            ink = 'white' if n > top * 0.5 else '#191919'
            ax.text(col, row - 0.06, f'{n:,}', ha='center', va='center', fontsize=22, color=ink)
            ax.text(col, row + 0.17, 'correct' if row == col else 'mistake',
                    ha='center', va='center', fontsize=11, color=ink)

    ax.axhline(0.5, color='white', linewidth=3)
    ax.axvline(0.5, color='white', linewidth=3)
    ax.set_xticks([0, 1], ['0: different', '1: same'], color='#191919')
    ax.set_yticks([0, 1], ['0: different', '1: same'], color='#191919')
    ax.set_xlabel('Model answer', color='#666666', labelpad=8)
    ax.set_ylabel('Right answer', color='#666666', labelpad=8)
    ax.set_title(title, color='#191919', fontsize=13, pad=12)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)

    MEDIA.mkdir(exist_ok=True)
    fig.savefig(MEDIA / filename, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('Picture saved: media/' + filename)
