import pandas as pd
import numpy as np
from sklearn import datasets
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc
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
    
for train_index, test_index in sss.split(X, y):
    X_train, X_test = X[train_index], X[test_index]
    y_train, y_test = y[train_index], y[test_index]
    break

# Cross-validation setup
kf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

loss_curves = []

# Store the results of cross-validation for later analysis
cv_results = {
    'test_score': [],
    'estimator': []
}

# Custom cross-validation loop
for fold, (train_idx, val_idx) in enumerate(kf.split(X_train, y_train)):
    print(f"\nTraining fold {fold+1}...")
    
    # Split the data into training and validation sets
    X_train_fold, X_val_fold = X_train[train_idx], X_train[val_idx]
    y_train_fold, y_val_fold = y_train[train_idx], y_train[val_idx]
    
    # Create the MLP model
    mlp_clf = MLPClassifier(hidden_layer_sizes=(500, 300), verbose=2, learning_rate_init=0.0005,
                            max_iter=1000, solver='adam', random_state=42)
    
    # Fit the model on this fold's training data
    mlp_clf.fit(X_train_fold, y_train_fold)
    
    # Store the test score for the fold
    cv_results['test_score'].append(mlp_clf.score(X_val_fold, y_val_fold))
    
    # Store the estimator (model) for later use
    cv_results['estimator'].append(mlp_clf)
    
    # Access the loss curve for this fold (after training)
    loss_curves.append(mlp_clf.loss_curve_)

# Now, plot the loss curve for each fold
plt.figure(figsize=(11, 6))

# Plot each fold's loss curve
for fold, loss_curve in enumerate(loss_curves):
    plt.plot(loss_curve, label=f"Fold {fold + 1}")

plt.title('Loss Curves for Each Fold in 10-fold Cross-Validation of MLP')
plt.xlabel('Iterations')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.show()

# Evaluate the best model based on test score
best_model = max(cv_results['estimator'], key=lambda e: cv_results['test_score'][cv_results['estimator'].index(e)])
y_pred = best_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.3f}")
classification_report_result = classification_report(y_test, y_pred, digits=3, zero_division=0)
print(classification_report_result)

# Labeling all the classes in our dataset
num_classes = 4
class_names = np.unique(y)  
shap_plotfour_colors = ['#3C96FF', '#F70000', '#7F32D9', '#F0A002'] #DM, HC, IGT, OB

# Introducing the SHAP Explainer
explainer = shap.KernelExplainer(best_model.predict_proba, X_train, feature_names=feature_names, max_evals=2 * X.shape[1] + 3) 
shap_values = explainer.shap_values(X_test)
shap_values_explainer = explainer(X_test)

cm = confusion_matrix(y_test, y_pred)
print(cm)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot()
plt.title('Confusion Matrix For the Test Set')
plt.show()

y_score = best_model.predict_proba(X_test)
y_binarized = label_binarize(y_test, classes=np.unique(y))
n_classes = y_binarized.shape[1]

fpr = dict()
tpr = dict()
roc_auc = dict()
for i in range(n_classes):
    fpr[i], tpr[i], _ = roc_curve(y_binarized[:, i], y_score[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

plt.figure(figsize=(10, 8))
class_names = {0: 'DM', 1: 'HC', 2: 'IGT', 3: 'OB'} 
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
