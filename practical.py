"""NumPy regression checks and regularization plots. Install numpy matplotlib scikit-learn."""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, LogisticRegression, Lasso, Ridge, ElasticNet
from sklearn.multiclass import OneVsRestClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(42)
X = rng.normal(size=(400, 3))
z = X @ [1., -2., .2] + .5
A = np.column_stack([X, np.ones(len(X))])
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for binary, reference in enumerate([LinearRegression(), LogisticRegression(C=1e6, tol=1e-10)]):
    y = rng.binomial(1, 1/(1+np.exp(-z))) if binary else z
    w = np.zeros(4)
    costs = []
    for step in range(1800):
        logits = A @ w
        pred = 1/(1+np.exp(-logits)) if binary else logits
        costs.append(np.mean(np.logaddexp(0, logits)-y*logits) if binary else np.mean((pred-y)**2))
        w -= .2 * A.T @ (pred-y) / len(y)
    reference.fit(X, y)
    np.testing.assert_allclose(w[:3], reference.coef_.ravel(), atol=.001)
    np.testing.assert_allclose(w[3], np.ravel(reference.intercept_)[0], atol=.001)
    ax[0].plot(costs[:150], label='Cross entropy' if binary else 'MSE')
alphas = np.logspace(-3, 3, 30)
for estimator in [Ridge, Lasso, ElasticNet]:
    ax[1].semilogx(alphas, [np.linalg.norm(estimator(alpha=a).fit(X,z).coef_) for a in alphas], label=estimator.__name__)
for panel in ax:
    panel.legend()
ax[0].set(xlabel='Iteration', ylabel='Cost')
ax[1].set(xlabel='Alpha', ylabel='Coefficient norm')
fig.tight_layout()
fig.savefig('regression.png')
X, y = load_iris(return_X_y=True)
a,b,c,d = train_test_split(X,y,stratify=y,random_state=42)
for model in [OneVsRestClassifier(LogisticRegression(max_iter=500)), LogisticRegression(max_iter=500)]:
    print(type(model).__name__, model.fit(a,c).score(b,d))
