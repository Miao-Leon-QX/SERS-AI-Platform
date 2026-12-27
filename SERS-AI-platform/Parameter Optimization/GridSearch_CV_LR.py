import pandas as pd
import numpy as np
from sklearn import datasets
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import make_classification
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
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from sklearn.model_selection import cross_validate, StratifiedShuffleSplit
import shap
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.cm import ScalarMappable
from mpl_toolkits.axes_grid1 import make_axes_locatable
from sklearn.preprocessing import StandardScaler
import matplotlib.cm as cm
import matplotlib.colors as mcolors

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

lr_clf = LogisticRegression(random_state=42, max_iter=100000)
param_grid = {
    'multi_class': ['multinomial', 'ovr'],
    'solver': ['lbfgs', 'sag', 'saga'],  
    'C': [0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 0, 1, 2, 5]  
}

grid_search = GridSearchCV(
    lr_clf,
    param_grid,
    cv=5,  
    scoring='accuracy',  
    n_jobs=-1 
)

grid_search.fit(X_train, y_train)

print("best parameter:", grid_search.best_params_)
print("best score:", grid_search.best_score_)

best_lr = grid_search.best_estimator_
y_pred = best_lr.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"test accuracy: {accuracy:.3f}")
classification_report_result = classification_report(y_test, y_pred, digits=3, zero_division=0)
print(classification_report_result)
