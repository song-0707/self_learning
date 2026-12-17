import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix

X, y = make_classification(n_samples=1000, n_features=5, n_informative=3, n_redundant=0,
                           weights=[0.9], flip_y=0, class_sep=0.8, random_state=0)
print(np.bincount(y))  # [901  99]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
print(X_train.shape)  # (750, 5)
print(X_test.shape)  # (250, 5)

print(np.bincount(y_test))  # [225  25]
y_base = np.zeros_like(y_test)

print(accuracy_score(y_test, y_base))  # 0.9
print(recall_score(y_test, y_base))  # 0.0

model = LogisticRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
tp = np.sum((y_test == 1) & (y_pred == 1))
fn = np.sum((y_test == 1) & (y_pred == 0))
tn = np.sum((y_test == 0) & (y_pred == 0))
fp = np.sum((y_test == 0) & (y_pred == 1))
print(f"TN: {tn}")  # TN: 225
print(f"FP: {fp}")  # FP: 0
print(f"FN: {fn}")  # FN: 20
print(f"TP: {tp}")  # TP: 5

accuracy = (tp + tn) / (tp + fn + tn + fp)
precision = tp / (tp + fp)
recall = tp / (tp + fn)
F1_score = (2 * precision * recall) / (precision + recall)
print(f"accuracy: {accuracy:.4f}")  # accuracy: 0.9200
print(f"precision: {precision:.4f}")  # precision: 1.0000
print(f"recall: {recall:.4f}")  # recall: 0.2000
print(f"F1-score: {F1_score:.4f}")  # F1-score: 0.3333

print(f"accuracy (sk): {accuracy_score(y_test, y_pred):.4f}")  # accuracy (sk): 0.9200
print(f"precision (sk): {precision_score(y_test, y_pred):.4f}")  # precision (sk): 1.0000
print(f"recall (sk): {recall_score(y_test, y_pred):.4f}")  # recall (sk): 0.2000
print(f"F1-score (sk): {f1_score(y_test, y_pred):.4f}")  # F1-score (sk): 0.3333

print(confusion_matrix(y_test, y_pred))
"""
[[225   0]
 [ 20   5]]
"""

p = model.predict_proba(X_test)[:, 1]
for t in [0.5, 0.3, 0.1]:
    y_pred = (p >= t).astype(int)
    print(f"precision (t = {t}): {precision_score(y_test, y_pred):.4f}")
    print(f"recall (t = {t}): {recall_score(y_test, y_pred):.4f}")
    print(f"F1-score (t = {t}): {f1_score(y_test, y_pred):.4f}")
    tp = np.sum((y_test == 1) & (y_pred == 1))
    fp = np.sum((y_test == 0) & (y_pred == 1))
    print(f"TP: {tp}")
    print(f"FP: {fp}", end="\n\n")
"""
precision (t = 0.5): 1.0000
recall (t = 0.5): 0.2000
F1-score (t = 0.5): 0.3333
TP: 5
FP: 0

precision (t = 0.3): 0.6923
recall (t = 0.3): 0.3600
F1-score (t = 0.3): 0.4737
TP: 9
FP: 4

precision (t = 0.1): 0.2250
recall (t = 0.1): 0.7200
F1-score (t = 0.1): 0.3429
TP: 18
FP: 62
"""
# When the threshold decreases from 0.5 to 0.1, precision drops while recall rises.
# A lower threshold makes the model classify more samples as class 1:
#   - TP increases (5 -> 9 -> 18), but FP increases much faster (0 -> 4 -> 62).
#   - precision = TP / (TP + FP): the denominator grows faster than the numerator,
#     so precision decreases (1.0000 -> 0.6923 -> 0.2250).
#   - FN decreases (20 -> 16 -> 7) because fewer true class-1 samples are missed.
#   - recall = TP / (TP + FN): TP + FN stays 25, TP grows,
#     so recall increases (0.2000 -> 0.3600 -> 0.7200).
# F1 is highest at t = 0.3 (0.4737), the best balance between precision and recall.
# Which threshold to choose depends on the cost of errors:
# if missing a positive (FN) is worse than a false alarm (FP), choose a lower threshold.