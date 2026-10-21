# Day 4 — Linear & Logistic Regression (from Scratch)

**AI/ML Internship · Week 1 · Day 4**

Implement the core ideas behind two foundational supervised-learning algorithms using NumPy, without calling a machine-learning estimator.

## Learning goals

- Understand the linear model: \(\hat y = Xw + b\)
- Implement Mean Squared Error (MSE)
- Train weights and bias using gradient descent
- Understand the sigmoid function and binary classification
- Implement binary cross-entropy loss and logistic-regression gradients
- Evaluate regression and classification predictions

## Files

| File | Purpose |
|---|---|
| `linear_regression_scratch.py` | Linear regression trained with gradient descent |
| `logistic_regression_scratch.py` | Binary logistic regression trained with gradient descent |

## Requirements

```bash
python -m pip install numpy
```

## Run

```bash
python linear_regression_scratch.py
python logistic_regression_scratch.py
```

## Key formulas

Linear regression:

\[
\hat y = Xw+b,\qquad MSE=\frac{1}{m}\sum_{i=1}^{m}(\hat y_i-y_i)^2
\]

Logistic regression:

\[
\sigma(z)=\frac{1}{1+e^{-z}},\qquad z=Xw+b
\]

Binary cross-entropy:

\[
L=-\frac{1}{m}\sum_i [y_i\log(p_i)+(1-y_i)\log(1-p_i)]
\]

## Notes

- The examples use small synthetic datasets so the math is easy to inspect.
- These are educational implementations, not production-ready estimators.
- A separate train/test split is used for evaluation. Feature scaling and data leakage should be considered for real datasets.

---

## Roadmap description

### Theory
- Linear regression: hypothesis, mean squared error (MSE) cost, normal equation vs gradient descent.
- Linear-regression assumptions and how to check them.
- Logistic regression: sigmoid, log-odds, binary cross-entropy, and decision boundary.
- Regularization: L1 (Lasso) vs L2 (Ridge) vs ElasticNet — geometry and effect on weights.
- Multiclass classification: one-vs-rest and softmax.

### Hands-on lab
- Implement linear regression from scratch in NumPy using gradient descent and a cost curve; compare coefficients with `sklearn.linear_model.LinearRegression`.
- Implement logistic regression from scratch; compare with `sklearn.linear_model.LogisticRegression`.
- Apply Ridge and Lasso; plot coefficient shrinkage against alpha.

### Expected deliverable
- `day04_regression_from_scratch.ipynb` (or organized Python equivalents). Scratch and scikit-learn results should match within a reasonable numerical tolerance.

### Practical completion checklist
- [ ] Train linear regression and record its cost curve.
- [ ] Explain the linear-regression assumptions.
- [ ] Implement sigmoid and binary cross-entropy.
- [ ] Compare scratch implementations against scikit-learn baselines.
- [ ] Compare Ridge, Lasso, and ElasticNet effects on coefficients.
- [ ] Explore one-vs-rest and softmax for multiclass classification.

### Note
The existing scripts are a starting point for the day; the full roadmap lab also requires regularization, multiclass discussion, and comparison against scikit-learn.
