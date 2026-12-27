import pandas as pd
import numpy as np
from sklearn import datasets
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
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
def cubic_kernel(X, Y=None):
    if Y is None:
        Y = X
    X = np.atleast_2d(X)
    Y = np.atleast_2d(Y)
    if X.shape[1] != Y.shape[1]:
        raise ValueError("X and Y must have the same number of features.")
    K = (X @ Y.T + 30) ** 3  # slightly inferior convergence behavior and overfitting issues brings barrier to parameter optimization, c = 30 is a recommended parameter constant to Cubic SVM.
    return K

csvm_clf = SVC(kernel=cubic_kernel, probability=True)  # max_iter should be more frequently set as more parameters lead to non-convergence
cv_results = cross_validate(csvm_clf, X_train, y_train, cv=10, 
                            return_train_score=True, 
                            return_estimator=True)
estimators = cv_results['estimator']
best_model = max(estimators, key=lambda e: cv_results['test_score'][estimators.index(e)])
y_pred = best_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.3f}")
classification_report_result = classification_report(y_test, y_pred, digits=3, zero_division=0)
print(classification_report_result)

num_classes = 4
class_names = np.unique(y)  
shap_plotfour_colors = ['#3C96FF', '#F70000', '#7F32D9', '#F0A002'] #DM, HC, IGT, OB

# Introducing the SHAP Explainer
explainer = shap.Explainer(best_model.predict_proba, X_train, feature_names=feature_names, max_evals=2 * X.shape[1] + 3) 
#because of its highly kernel complexity, KernelExplainer is predicted to cost double explaining time compared to Quadratic kernel, and bring unaffordable burden to cpu, it may prefer to use the PermutationExplainer. 
shap_values = explainer.shap_values(X_test)
shap_values_explainer = explainer(X_test)

cm = confusion_matrix(y_test, y_pred)
print(cm)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot()
plt.title('Confusion Matrix For the Test Set')
plt.show()

y_score = best_model.decision_function(X_test)
y_binarized = label_binarize(y_test, classes=np.unique(y))
n_classes = y_binarized.shape[1]
fpr = dict()
tpr = dict()
roc_auc = dict()
for i in range(n_classes):
    fpr[i], tpr[i], _ = roc_curve(y_binarized[:, i], y_score[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

plt.figure(figsize=(10, 8))
class_names = {0: 'DM', 1: 'HC', 2: 'IGT', 3: 'OB'}  # Custom class 
plt.figure(figsize=(10, 8))
for i in range(n_classes):
    plt.plot(fpr[i], tpr[i], label=f'ROC curve of {class_names[i]} (area = {roc_auc[i]:.2f})')

plt.plot([0, 1], [0, 1], 'k--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic for Multi-class Data in Test Set')
plt.legend(loc="lower right")
plt.show()

for i in range(n_classes):
    print(f'Class {class_names[i]} AUC: {roc_auc[i]:.2f}')

feature_importances_ori = np.abs(shap_values).mean(0)  
feature_importances = np.mean(feature_importances_ori, axis=1)
top_indices = np.argsort(feature_importances)[::-1][:15] 

print("top 15 Raman shifts and their rank：")
for rank, idx in enumerate(top_indices, start=1):
    print(f"Rank {rank}: {feature_names[idx]} with SHAP value {feature_importances[idx]}")
