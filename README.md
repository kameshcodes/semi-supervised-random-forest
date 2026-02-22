# Semi-Supervised Random Forests (SSRF)

This repository contains my implementation of the Semi-Supervised Random Forest (SSRF) algorithm, based on the 2009 paper *"Semi-Supervised Random Forests"* by Leistner et al. 

> **Course**: [IE506: Machine Learning](https://www.ieor.iitb.ac.in/acad/courses/ie506) (Jan-Apr 2024)  
> **Instructor**: Prof. P. Balamurugan  
> **Author**: Kamesh Dubey (Roll No: 22N0088)

## The Data Shift: From Caltech-101 to Digits

When I presented this in my midterms presentation and benchmarking till final presentation, I used the **Caltech-101 dataset**. To keep things manageable, I filtered it down to the 5 classes that had the maximum number of samples. However, training models on high-dimensional computer vision features is painfully slow. 

For the final presentation, we had strict instructions to be fast and easily reproducible for grading. So, I updated the codebase to use the **Scikit-Learn Digits dataset** instead. It's much lighter, but still proves the SSRF concept perfectly:
- **What it is**: 8x8 grayscale images of handwritten digits (0-9).
- **Size**: 1,797 samples total (64 features each).
- **The Split**: I'm using an extreme semi-supervised split—just **30 labeled samples**, alongside **1,227 unlabeled samples**, and holding out 540 for testing. 

## Quickstart Guide

The pipeline automatically caches the data splits on the first run, making subsequent executions instant.

**1. Clone the repository**
```bash
git clone https://github.com/kameshcodes/semi-supervised-random-forest.git
cd semi-supervised-random-forest
```

**2. Setup your environment & run (Choose one)**

*Option A: Using `uv` (Recommended for maximum speed)*
```bash
uv venv
source .venv/bin/activate    # On macOS/Linux
# .venv\Scripts\activate     # On Windows

uv sync
python main.py
```

*Option B: Using standard Python `venv`*
```bash
python -m venv .venv
source .venv/bin/activate    # On macOS/Linux
# .venv\Scripts\activate     # On Windows

pip install -r requirements.txt
python main.py
```

## What Happens Under the Hood?

Instead of standard supervised tree-building, this implementation relies on **deterministic annealing** mapped to an **inverse cooling schedule**, combined with **margin-based pseudo-labeling**. This allows the model to iteratively mine the massive pool of unlabeled data, confidently expanding its knowledge base without getting poisoned by early, noisy predictions.


## Benchmark Results
Here is the final evaluation on the held-out 540 test samples for the **Digits dataset**, comparing the supervised fallback against the SSRF implementation:

```text
  ==========================================================================
                      COMPARISON TABLE (all values in %)                    
  --------------------------------------------------------------------------
  Random Forest:  30 labeled samples only
  SSRF:    30 labeled + 1227 unlabeled samples
  --------------------------------------------------------------------------
  Method                         Accuracy  Precision     Recall   F1-Score
  --------------------------------------------------------------------------
  Random Forest (supervised)        73.15      73.44      73.15      72.78
  SSRF (semi-supervised)            76.67      78.12      76.67      76.29
  --------------------------------------------------------------------------
  Gain (SSRF - RF)                  +3.52      +4.68      +3.52      +3.51
  ==========================================================================
```
