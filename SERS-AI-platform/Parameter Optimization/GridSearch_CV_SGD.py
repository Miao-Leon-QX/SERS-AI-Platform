import pandas as pd
import numpy as np
from sklearn import datasets
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
from sklearn.utils import Bunch
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize
from sklearn.model_selection import cross_validate
import shap
import seaborn as sns

file_path = 'input file path'
ult = pd.read_csv(file_path)
A = ult.iloc[:, :-1]
B = ult.iloc[:, -1]
feature_names = A.columns.tolist()
T2DM = Bunch(data=A.values, target=B.values, feature_names=feature_names)
X = T2DM.data
y = T2DM.target
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
sss = StratifiedShuffleSplit(test_size=0.3, random_state=42)
for train_index, test_index in sss.split(X, y):
    X_train, X_test = X[train_index], X[test_index]
    y_train, y_test = y[train_index], y[test_index]
    break
sgd_clf = SGDClassifier(max_iter=5000, random_state=42)
param_grid = {
    'alpha': [0, 0.0001, 0.001, 0.002, 0.005, 0.01, 0.05, 0.1, 0.5, 1],
    'eta0': [0.01, 0.1, 0.5, 1.0],
    'learning_rate': ['constant', 'invscaling', 'adaptive'],
    'loss': ['hinge', 'squared_hinge', 'log'],
    'penalty': ['l2', 'l1', 'elasticnet']
}
grid_search = GridSearchCV(
    estimator=sgd_clf,
    param_grid=param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=-1,
    verbose=1
)
grid_search.fit(X_train, y_train)
print(f"\n best parameter: {grid_search.best_params_}")
print(f"\n best score: {grid_search.best_score_:.4f}")
best_sgd = grid_search.best_estimator_
y_pred = best_sgd.predict(X_test)
test_accuracy = accuracy_score(y_test, y_pred)
print(f"\n test accuracy: {test_accuracy:.4f}")  
