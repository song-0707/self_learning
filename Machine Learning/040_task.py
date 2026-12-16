import numpy as np
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(0)
X0 = rng.normal([0, 0], 1, (100, 2))
X1 = rng.normal([2, 2], 1, (100, 2))
X = np.vstack([X0, X1])
y = np.hstack([np.zeros(100, dtype=int), np.ones(100, dtype=int)])
q = np.array([1, 1])

euclidean_dist = np.linalg.norm(X - q, axis=1)
idx = np.argsort(euclidean_dist)[:5]
print(idx)  # [143 182  59  60   3]
dist_nearest_5 = euclidean_dist[idx]
print(np.round(dist_nearest_5, 4))  # [0.0706 0.184  0.2272 0.2635 0.3086]
label = y[idx]
print(label)  # [1 1 0 0 0]

pred = np.bincount(label).argmax()
print(pred)  # 0

def knn_predict(X_train, y_train, X_query, k):
    preds = []
    for q in X_query:
        euclid_dist = np.linalg.norm(X_train - q, axis=1)
        idx = np.argsort(euclid_dist)[:k]
        label = y_train[idx]
        pred = np.bincount(label).argmax()
        preds.append(pred)
    return np.array(preds)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)
print(X_train.shape)  # (150, 2)
print(X_test.shape)  # (50, 2)

for k in [1, 3, 5, 15, 51]:
    y_pred = knn_predict(X_train, y_train, X_test, k)
    acc = np.mean(y_pred == y_test)
    print(f"k = {k}, acc={acc:.2f}")
"""
k = 1, acc=0.88
k = 3, acc=0.90
k = 5, acc=0.92
k = 15, acc=0.90
k = 51, acc=0.90
"""