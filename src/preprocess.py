"""Turn DEAM audio and dynamic annotations into train/val/test .npz files.

    python preprocess.py --data /path/to/DEAM --out data
"""
import argparse
import json
from pathlib import Path

import librosa
import numpy as np
import pandas as pd

from audio import FRAMES, SAMPLES, SR, log_mel

START, END = 15.0, 45.0   # seconds of each song that we use
HOP_SEC = 2.5             # step between window starts (50% overlap)
LABEL_STEP = 0.5          # DEAM dynamic labels are at 2 Hz
SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}


def find_one(root, name):
    """Find the averaged dynamic annotation file, wherever it was unzipped."""
    hits = [p for p in root.rglob(name) if "dynamic" in str(p).lower()]
    if len(hits) != 1:
        raise SystemExit(f"Expected one dynamic {name} under {root}, found: {hits}")
    return hits[0]


def load_labels(path):
    """CSV -> (DataFrame indexed by song_id, label times in seconds)."""
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    df = df.set_index("song_id")
    cols = [c for c in df.columns if c.startswith("sample_")]
    times = np.array([int(c[len("sample_"):-len("ms")]) / 1000 for c in cols])
    return df[cols], times


def window_starts():
    last = END - SAMPLES / SR
    return np.arange(START, last + 1e-6, HOP_SEC)


def window_label(row, times, start):
    """Mean label inside the window, or None if under 80% of it is annotated."""
    length = SAMPLES / SR
    values = row[(times >= start) & (times < start + length)]
    values = values[~np.isnan(values)]
    if len(values) < 0.8 * length / LABEL_STEP:
        return None
    return float(values.mean())


def process_song(path, arousal, valence, a_times, v_times):
    """Yield (mel, [arousal, valence], start) for each usable window of one song."""
    y, _ = librosa.load(path, sr=SR, mono=True, duration=END + 1)
    for start in window_starts():
        first = int(round(start * SR))
        clip = y[first:first + SAMPLES]
        if len(clip) < SAMPLES:
            break
        a = window_label(arousal, a_times, start)
        v = window_label(valence, v_times, start)
        if a is None or v is None:
            continue
        yield log_mel(clip).astype(np.float16), [a, v], start


def split_songs(song_ids, seed):
    ids = np.array(sorted(song_ids))
    np.random.default_rng(seed).shuffle(ids)
    n_train = int(len(ids) * SPLITS["train"])
    n_val = int(len(ids) * SPLITS["val"])
    return {"train": ids[:n_train],
            "val": ids[n_train:n_train + n_val],
            "test": ids[n_train + n_val:]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True, help="folder with DEAM unzipped")
    p.add_argument("--out", type=Path, default=Path("data"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, help="only use N songs, for a quick test")
    args = p.parse_args()

    arousal, a_times = load_labels(find_one(args.data, "arousal.csv"))
    valence, v_times = load_labels(find_one(args.data, "valence.csv"))
    audio = {int(f.stem): f for f in args.data.rglob("*.mp3") if f.stem.isdigit()}
    song_ids = sorted(set(audio) & set(arousal.index) & set(valence.index))
    if not song_ids:
        raise SystemExit("No song has audio and both labels. Check the --data folder.")
    if args.limit:
        song_ids = song_ids[:args.limit]
    print(f"{len(song_ids)} songs with audio and labels")

    args.out.mkdir(parents=True, exist_ok=True)
    summary = {"seed": args.seed, "label_order": ["arousal", "valence"]}
    skipped = []
    for split, ids in split_songs(song_ids, args.seed).items():
        mels, labels, songs, starts = [], [], [], []
        for i, song in enumerate(ids.tolist(), 1):
            try:
                windows = list(process_song(audio[song], arousal.loc[song].to_numpy(float),
                                            valence.loc[song].to_numpy(float),
                                            a_times, v_times))
            except Exception as e:  # a broken mp3 should not stop the whole run
                print(f"  song {song} failed: {e}")
                windows = []
            if not windows:
                skipped.append(song)
            for mel, label, start in windows:
                mels.append(mel)
                labels.append(label)
                songs.append(song)
                starts.append(start)
            if i % 100 == 0:
                print(f"  {split}: {i}/{len(ids)} songs")

        if not mels:
            raise SystemExit(f"The {split} split is empty. Use more songs.")
        x = np.stack(mels)
        y = np.array(labels, dtype=np.float32)
        if np.abs(y).max() > 1:
            raise SystemExit("Labels fall outside [-1, 1]. Are these the dynamic files?")
        np.savez(args.out / f"{split}.npz", mel=x, labels=y,
                 song_id=np.array(songs), start=np.array(starts, dtype=np.float32))
        summary[split] = {"songs": len(set(songs)), "windows": len(x)}
        if split == "train":   # normalisation statistics come from train only
            summary["mel_mean"] = float(x.mean(dtype=np.float64))
            summary["mel_std"] = float(x.astype(np.float32).std(dtype=np.float64))
        print(f"{split}: {summary[split]}, mel shape {x.shape[1:]} (frames={FRAMES})")

    summary["skipped_songs"] = skipped
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Done. Skipped {len(skipped)} songs. Files are in {args.out}/")


if __name__ == "__main__":
    main()
