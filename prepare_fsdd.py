"""Download FSDD and convert every recording into a 13-coefficient MFCC sequence.
Creates X.npy (object array of (T_i, 13) arrays) and y.npy (digit labels)."""
import glob
import os
import subprocess

import librosa
import numpy as np

REPO = "free-spoken-digit-dataset"
if not os.path.isdir(REPO):
    subprocess.run(["git", "clone", "-q",
                    "https://github.com/Jakobovski/free-spoken-digit-dataset.git"], check=True)

seqs, labels = [], []
for f in sorted(glob.glob(f"{REPO}/recordings/*.wav")):
    audio, sr = librosa.load(f, sr=8000)
    # 32 ms window, 10 ms hop
    m = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13, n_fft=256, hop_length=80).T
    seqs.append(m)
    labels.append(int(os.path.basename(f).split("_")[0]))  # filename: digit_speaker_idx.wav

X = np.empty(len(seqs), dtype=object)
for i, s in enumerate(seqs):
    X[i] = s
np.save("X.npy", X)
np.save("y.npy", np.array(labels))
print(len(seqs), "sequences saved; first has shape", seqs[0].shape)
