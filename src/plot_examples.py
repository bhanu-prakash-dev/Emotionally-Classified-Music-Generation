"""Plot calm and high-energy training windows side by side.

    python plot_examples.py --data data
"""
import argparse
from pathlib import Path

import librosa.display
import matplotlib.pyplot as plt
import numpy as np

from audio import FMAX, FMIN, HOP, SR


def pick(order, songs, n):
    """First n windows in the given order, each from a different song."""
    chosen, seen = [], set()
    for i in order:
        if songs[i] not in seen:
            chosen.append(i)
            seen.add(songs[i])
        if len(chosen) == n:
            break
    return chosen


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", default="calm_vs_energetic.png")
    args = p.parse_args()

    d = np.load(args.data / "train.npz")
    mel, labels, songs = d["mel"], d["labels"], d["song_id"]
    order = np.argsort(labels[:, 0])          # sort by arousal
    columns = [("Calm", pick(order, songs, 3)),
               ("High energy", pick(order[::-1], songs, 3))]
    rows = min(len(idx) for _, idx in columns)

    vmin, vmax = np.percentile(mel.astype(np.float32), [1, 99.5])
    fig, axes = plt.subplots(rows, 2, figsize=(12, 3 * rows),
                             squeeze=False, layout="constrained")
    for col, (name, idx) in enumerate(columns):
        for row in range(rows):
            i = idx[row]
            img = librosa.display.specshow(
                mel[i].astype(np.float32), sr=SR, hop_length=HOP, fmin=FMIN, fmax=FMAX,
                x_axis="time", y_axis="mel", vmin=vmin, vmax=vmax, ax=axes[row, col])
            axes[row, col].set_title(
                f"{name}: song {songs[i]}, arousal {labels[i, 0]:.2f}, "
                f"valence {labels[i, 1]:.2f}")
    fig.colorbar(img, ax=axes, label="log magnitude")
    fig.savefig(args.out, dpi=120)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
