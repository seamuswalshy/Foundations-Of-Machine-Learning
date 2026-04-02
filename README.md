# Machine Learning From Scratch: Linear Systems to CNNs

A comprehensive implementation of core machine learning algorithms built from first principles using NumPy and PyTorch.

## Overview

This project demonstrates a progression through fundamental ML concepts, with each algorithm implemented from scratch (no scikit-learn):

| # | Topic | Approach |
|---|-------|----------|
| 1 | **Linear Systems** | Minimum-norm (underdetermined) and least-squares (overdetermined) solvers via normal equations |
| 2 | **Bayesian Inference** | Posterior probability estimation using Bayes' theorem |
| 3 | **Linear Regression** | Closed-form ridge regression + gradient descent (full-batch & mini-batch SGD) |
| 4 | **Logistic Regression** | Numerically stable sigmoid, softplus loss, and gradient descent training |
| 5 | **K-Means Clustering** | K-means++ initialisation on hand-crafted invariant image features (Hu moments, compactness, radial profiles) |
| 6 | **CNN Classifier** | Lightweight PyTorch CNN (<150k params) for polygon shape classification |

## Key Technical Highlights

- **Numerical stability**: Piecewise sigmoid and softplus implementations to prevent overflow/underflow
- **Gradient validation**: Analytic gradients verified against central-difference numerical gradients
- **Invariant features**: Rotation/translation/scale-invariant feature extraction using Hu moments, eccentricity, and radial histograms
- **From-scratch implementations**: All algorithms (except the CNN) use only NumPy — no ML library calls

## Requirements

```
numpy
matplotlib
Pillow
torch
```

## Usage

Open `ml_from_scratch_portfolio.ipynb` in Jupyter and run all cells. All data is generated synthetically within the notebook — no external datasets required.

## License

MIT
