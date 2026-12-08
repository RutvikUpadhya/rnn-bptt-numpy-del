# RNN with Backpropagation Through Time in NumPy

A vanilla RNN and its BPTT written from scratch in NumPy (no PyTorch/TensorFlow),
used to classify spoken digits (0-9) from MFCC sequences of the
[Free Spoken Digit Dataset](https://github.com/Jakobovski/free-spoken-digit-dataset).

## What's inside
- Many-to-one RNN (tanh hidden units, softmax on the last valid timestep)
- Batched training with padding + masking for variable-length sequences
- Manual BPTT, global-norm gradient clipping, Adam optimizer
- Numerical gradient check using central differences
- Visualizations: hidden-state heatmaps, PCA trajectories, mean final state per digit,
  gradient magnitude vs. time, training curves, confusion matrix

## Run it
```
pip install -r requirements.txt
python prepare_fsdd.py                       # downloads FSDD, creates X.npy and y.npy
python rnn_bptt_digits.py --x X.npy --y y.npy --epochs 40
```
Running `python rnn_bptt_digits.py` with no arguments uses built-in synthetic data as a quick demo.
Figures are saved in `rnn_outputs/`.

## Results
- **Gradient check:** max relative error about 1e-9 for every parameter (all PASS)
- **Test accuracy:** 86.2% (hidden size 64, 40 epochs)

![Training curves](results/training_curves.png)
![Confusion matrix](results/confusion_matrix.png)
![Hidden-state heatmaps](results/hidden_heatmaps.png)
![Gradient flow](results/gradient_flow.png)

## Limitations
- The train/val/test split is random across recordings, and FSDD has only 6 speakers, so the same
  speakers appear in train and test. Accuracy is therefore somewhat optimistic; a speaker-independent
  split would be a more honest evaluation.
- A plain RNN suffers from vanishing gradients on long sequences (see the gradient-flow plot), which
  limits accuracy. LSTM/GRU cells are the standard fix.
