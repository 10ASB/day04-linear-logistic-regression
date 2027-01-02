"""Linear regression from scratch using NumPy and batch gradient descent."""
import numpy as np


def fit_linear_regression(X, y, learning_rate=0.05, epochs=2000):
    """Fit y_hat = X @ weights + bias using mean squared error."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y[:, 0]
    if y.ndim != 1 or not np.isfinite(y).all():
        raise ValueError("Expected one finite target per row.")

    if X.ndim != 2 or X.shape[0] != y.shape[0]:
        raise ValueError("X must be 2D and have the same number of rows as y.")
    if not isinstance(epochs, (int, np.integer)) or isinstance(epochs, bool):
        raise ValueError("epochs must be an integer.")
    if not np.isfinite(learning_rate) or learning_rate <= 0 or epochs <= 0:
        raise ValueError("learning_rate and epochs must be positive.")

    if not X.size or not np.isfinite(X).all():
        raise ValueError("Expected nonempty finite training features.")
    n_samples, n_features = X.shape
    weights = np.zeros(n_features)
    bias = 0.0
    losses = []

    for _ in range(epochs):
        predictions = X @ weights + bias
        errors = predictions - y
        losses.append(float(np.mean(errors ** 2)))

        grad_w = (2 / n_samples) * (X.T @ errors)
        grad_b = 2 * np.mean(errors)
        weights -= learning_rate * grad_w
        bias -= learning_rate * grad_b

    return weights, bias, losses


def predict(X, weights, bias):
    return np.asarray(X, dtype=float) @ weights + bias


def main():
    rng = np.random.default_rng(42)
    X = np.linspace(0, 10, 120).reshape(-1, 1)
    y = 4.0 + 2.5 * X[:, 0] + rng.normal(0, 1.2, size=len(X))

    indices = rng.permutation(len(X))
    split = int(0.8 * len(X))
    train_idx, test_idx = indices[:split], indices[split:]

    # Scale feature using training statistics only.
    mean = X[train_idx].mean(axis=0)
    std = X[train_idx].std(axis=0)
    std[std == 0] = 1
    X_train = (X[train_idx] - mean) / std
    X_test = (X[test_idx] - mean) / std

    weights, bias, losses = fit_linear_regression(
        X_train, y[train_idx], learning_rate=0.05, epochs=2000
    )
    predictions = predict(X_test, weights, bias)
    mse = np.mean((predictions - y[test_idx]) ** 2)

    print("Linear Regression from Scratch")
    print("Weights:", weights)
    print("Bias:", round(float(bias), 4))
    print("Final training MSE:", round(losses[-1], 4))
    print("Test MSE:", round(float(mse), 4))
    print("First 5 predictions:", np.round(predictions[:5], 2))
    print("First 5 actual values:", np.round(y[test_idx][:5], 2))


if __name__ == "__main__":
    main()
