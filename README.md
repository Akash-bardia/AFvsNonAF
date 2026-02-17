
# Multimodal AF Detection Using ECG + PPG Spectrograms (CNN + BiLSTM)

## Project Overview

This project implements a **multimodal deep learning framework** for detecting **Atrial Fibrillation (AF)** using both:

* **ECG (Electrocardiogram)**
* **PPG (Photoplethysmogram)**

Instead of using raw time-domain signals directly, the system converts signals into **log-scaled STFT spectrograms**, capturing time–frequency characteristics of cardiac rhythm irregularities.

The final model combines:

* **2D Convolutional Neural Networks (CNN)**
* **Bidirectional LSTM (BiLSTM)**

for spatial–temporal feature learning.

---

## Key Features

* Dual-signal input (ECG + PPG)
* STFT-based spectrogram representation
* Subject-level stratified split (no data leakage)
* Class imbalance handling using class weights
* CNN feature extraction
* BiLSTM temporal modeling
* Early stopping and learning rate scheduling
* ROC, PR curve, F1 threshold tuning
* Raw signal + spectrogram visualization

---

## Dataset

The dataset consists of WFDB-formatted records:

* AF records (label = 1)
* Non-AF records (label = 0)

Each record must contain:

* Channel 0 → PPG
* Channel 1 → ECG

Data is loaded using the `wfdb` library.

---

## Signal Processing Pipeline

### 1. Preprocessing

For each signal:

* Median filtering (kernel = 5)
* Bandpass filtering:

  * PPG: 0.5 – 8 Hz
  * ECG: 0.5 – 40 Hz
* Z-score normalization

Sampling frequency: **125 Hz**

---

### 2. Segmentation

* Window length: **15 seconds**
* 50% overlap
* Segments extracted from full signal

---

### 3. Spectrogram Generation

Short-Time Fourier Transform (STFT):

* `nperseg = 256`
* `noverlap = 128`
* Log-scaled magnitude: `log1p(|Zxx|)`

Each segment produces:

```
(Frequency_bins × Time_bins × 2 channels)
```

Channel 0 → PPG spectrogram
Channel 1 → ECG spectrogram

---

## Data Splitting Strategy

Subject-level split to prevent leakage:

* 60% Training
* 20% Validation
* 20% Testing

Stratified based on AF/Non-AF distribution.

---

## Model Architecture

### CNN + BiLSTM Hybrid Model

```
Input (Freq × Time × 2)

→ Conv2D (32 filters)
→ BatchNorm
→ MaxPool
→ Dropout

→ Conv2D (64 filters)
→ BatchNorm
→ MaxPool
→ Dropout

→ Conv2D (128 filters)
→ BatchNorm
→ MaxPool
→ Dropout

→ Permute + Reshape

→ Bidirectional LSTM (64 units)

→ Dense (64)
→ Dropout

→ Output (Sigmoid)
```

---

## Training Configuration

* Optimizer: Adam (lr = 1e-4)
* Loss: Binary Crossentropy with label smoothing (0.05)
* Batch size: 8
* Epochs: 25
* Class weighting for imbalance
* EarlyStopping (monitor: val_auc)
* ReduceLROnPlateau

Metrics tracked:

* Accuracy
* AUC

---

## Evaluation Metrics

On test set:

* ROC AUC
* Precision
* Recall
* F1-score
* Confusion Matrix
* ROC Curve
* Precision-Recall Curve
* Threshold tuning (F1 vs threshold)

---

## Visualizations Included

* Confusion matrix
* ROC curve
* Precision-Recall curve
* F1 vs threshold plot
* Training loss curve
* Validation loss curve
* AUC curves
* Raw ECG & PPG signals (10 sec)
* Spectrogram visualization (ECG + PPG)

---

## Project Structure

```
project/
│
├── AFvsnonAF.ipynb        # Full implementation
├── README.md              # Documentation
```

---

## Requirements

Install dependencies:

```bash
pip install numpy scipy matplotlib scikit-learn tensorflow wfdb
```

---

## How to Run

1. Update dataset paths:

```python
af_folder = "path_to_af_folder"
non_af_folder = "path_to_non_af_folder"
```

2. Run the notebook sequentially.

3. Ensure each WFDB record contains:

   * Channel 0: PPG
   * Channel 1: ECG

---

## Model Input Shape

```
(Frequency_bins, Time_bins, 2)
```
Automatically determined from training data.

---

## Why Spectrogram + CNN + BiLSTM?

* Spectrogram captures AF-related frequency irregularities.
* CNN extracts local spatial frequency features.
* BiLSTM captures temporal rhythm dynamics.
* Combining ECG and PPG improves robustness.

---

## Applications

* Wearable AF screening systems
* Remote cardiac monitoring
* Clinical decision support
* Telemedicine platforms
* Edge-device health diagnostics

---

## Future Improvements

* Replace STFT with Wavelet Transform
* Attention-based temporal modeling
* Transformer-based architectures
* Larger clinical dataset validation
* Real-time inference pipeline
* Cross-dataset generalization testing

---

## Research Significance

This project demonstrates:

* Multimodal biomedical signal fusion
* Time-frequency representation learning
* Deep learning for arrhythmia detection
* Proper subject-level data separation
* Clinical-grade evaluation methodology
