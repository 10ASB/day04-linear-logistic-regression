"""Binary logistic regression from scratch using NumPy."""
import numpy as np


def sigmoid(z):
    # Clipping keeps exp() in a numerically safe range.
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


def fit_logistic_regression(X, y, learning_rate=0.1, epochs=3000):
    """Fit a binary classifier using binary cross-entropy and gradient descent."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y[:, 0]
    if y.ndim != 1 or not np.isfinite(y).all():
        raise ValueError("Expected one finite target per row.")

    if X.ndim != 2 or X.shape[0] != y.shape[0]:
        raise ValueError("X must be 2D and have the same number of rows as y.")
    if not X.size or not np.isfinite(X).all():
        raise ValueError("Expected nonempty finite training features.")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("y must contain only binary labels 0 and 1.")
    if not isinstance(epochs, (int, np.integer)) or isinstance(epochs, bool):
        raise ValueError("epochs must be an integer.")
    if not np.isfinite(learning_rate) or learning_rate <= 0 or epochs <= 0:
        raise ValueError("learning_rate and epochs must be positive.")

    n_samples, n_features = X.shape
    weights = np.zeros(n_features)
    bias = 0.0
    losses = []

    for _ in range(epochs):
        logits = X @ weights + bias
        probabilities = sigmoid(logits)
        # Compute cross-entropy in logit space to avoid clipping large losses.
        signed = np.where(y == 1, -logits, logits)
        loss = np.logaddexp(0, signed).mean()
        losses.append(float(loss))

        grad_w = (X.T @ (probabilities - y)) / n_samples
        grad_b = np.mean(probabilities - y)
        weights -= learning_rate * grad_w
        bias -= learning_rate * grad_b

    return weights, bias, losses


def predict_proba(X, weights, bias):
    return sigmoid(np.asarray(X, dtype=float) @ weights + bias)


def predict(X, weights, bias, threshold=0.5):
    return (predict_proba(X, weights, bias) >= threshold).astype(int)


def main():
    rng = np.random.default_rng(7)
    # Two numeric features with a learnable binary boundary.
    X = rng.normal(size=(300, 2))
    true_score = 1.8 * X[:, 0] - 1.2 * X[:, 1] + 0.3
    probabilities = sigmoid(true_score)
    y = (rng.random(len(X)) < probabilities).astype(int)

    indices = rng.permutation(len(X))
    split = int(0.8 * len(X))
    train_idx, test_idx = indices[:split], indices[split:]

    mean = X[train_idx].mean(axis=0)
    std = X[train_idx].std(axis=0)
    std[std == 0] = 1
    X_train = (X[train_idx] - mean) / std
    X_test = (X[test_idx] - mean) / std

    weights, bias, losses = fit_logistic_regression(
        X_train, y[train_idx], learning_rate=0.1, epochs=3000
    )
    predictions = predict(X_test, weights, bias)
    accuracy = np.mean(predictions == y[test_idx])

    tp = np.sum((predictions == 1) & (y[test_idx] == 1))
    fp = np.sum((predictions == 1) & (y[test_idx] == 0))
    fn = np.sum((predictions == 0) & (y[test_idx] == 1))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    print("Logistic Regression from Scratch")
    print("Weights:", np.round(weights, 4))
    print("Bias:", round(float(bias), 4))
    print("Final training cross-entropy:", round(losses[-1], 4))
    print("Test accuracy:", round(float(accuracy), 4))
    print("Test precision:", round(float(precision), 4))
    print("Test recall:", round(float(recall), 4))
    print("First 10 predictions:", predictions[:10])
    print("First 10 actual labels:", y[test_idx][:10])


if __name__ == "__main__":
    main()
