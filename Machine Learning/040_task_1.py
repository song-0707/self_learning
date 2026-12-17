import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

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

for k in [1, 3, 5, 15, 51]:
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    y_pred = knn_predict(X_train, y_train, X_test, k)
    print(f"number of different prediction (k = {k}): {np.sum(pred != y_pred)}")
    print(f"accuracy (k = {k}) = {model.score(X_test, y_test):.2f}", end="\n\n")

"""
number of different prediction (k = 1): 0
accuracy (k = 1) = 0.88

number of different prediction (k = 3): 0
accuracy (k = 3) = 0.90

number of different prediction (k = 5): 0
accuracy (k = 5) = 0.92

number of different prediction (k = 15): 0
accuracy (k = 15) = 0.90

number of different prediction (k = 51): 0
accuracy (k = 51) = 0.90
"""
# k = 5 gives the best test accuracy (0.92).
# k = 1 is lower because the prediction depends on only the single nearest point.
# If that point is noise (a point of the other class lying nearby), the prediction is wrong.
# So a small k is very sensitive to noise -> overfitting.
# A very large k (e.g. 51) averages over too many points and blurs the boundary -> underfitting.
# A medium k (here k = 5) balances the two.
