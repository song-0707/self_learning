import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

np.set_printoptions(suppress=True)

def softmax(z):
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)

print(np.round(softmax([2.0, 1.0, 0.1]), 4), np.sum(softmax([2.0, 1.0, 0.1])))  # [0.659  0.2424 0.0986] 1.0
print(np.round(softmax([1000.0, 1001.0, 1002.0]), 4))  # [0.09   0.2447 0.6652]
print(np.round(softmax(np.array([[2.0, 1.0, 0.1], [0.0, 0.0, 0.0]])), 4))
"""
[[0.659  0.2424 0.0986]
 [0.3333 0.3333 0.3333]]
"""

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)
print(X_train.shape)  # (112, 4)
print(X_test.shape)  # (38, 4)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
w, b = model.coef_, model.intercept_
print(w.shape)  # (3, 4)
print(b.shape)  # (3,)
print(f"accuracy: {np.round(model.score(X_test, y_test), 4)}")  # accuracy: 0.9737

X_test_3 = X_test[:3]
logit = X_test_3 @ w.T + b
print(logit.shape)  # (3, 3)

p_own = softmax(logit)
p_sk = model.predict_proba(X_test_3)
print(np.round(p_own, 4))
"""
[[0.0001 0.0562 0.9437]
 [0.0127 0.9604 0.0269]
 [0.9844 0.0156 0.    ]]
"""
print(np.abs(p_own - p_sk).max())  # 0.0
y_pred = model.predict(X_test)
print(confusion_matrix(y_test, y_pred))
"""
[[13  0  0]
 [ 0 15  1]
 [ 0  0  9]]
"""

print(classification_report(y_test, y_pred, target_names=load_iris().target_names, digits=4))
"""
              precision    recall  f1-score   support

      setosa     1.0000    1.0000    1.0000        13
  versicolor     1.0000    0.9375    0.9677        16
   virginica     0.9000    1.0000    0.9474         9

    accuracy                         0.9737        38
   macro avg     0.9667    0.9792    0.9717        38
weighted avg     0.9763    0.9737    0.9740        38
"""
# setosa is never confused: its petals are much smaller (petal width < 1 cm),
# so it is clearly separated from the other two classes.
# versicolor and virginica overlap in petal size (petal width ~1.4-1.8 cm),
# so flowers in that overlap region are hard to separate.
# The only error: 1 versicolor predicted as virginica (row 2, col 3)
# -> versicolor recall = 15/16 = 0.9375, virginica precision = 9/10 = 0.9000.