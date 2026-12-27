import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.utils import Bunch
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize
from sklearn.model_selection import cross_validate 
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
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler, LabelEncoder
import time

file_path = 'input file path'
ult = pd.read_csv(file_path)
A = ult.iloc[:, :-1]  
B = ult.iloc[:, -1]   
feature_names = A.columns.tolist()
X = A.values
y = B.values

num_classes = 4
class_names = np.unique(y)  
shap_plotfour_colors = ['#3C96FF', '#F70000', '#7F32D9', '#F0A002'] #DM, HC, IGT, OB
n_classes = 4

# Data preprocessing (scaling and encoding)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

sss = StratifiedShuffleSplit(test_size=0.3, random_state=42)
train_index, test_index = next(sss.split(X, y))
X_train, X_test = X[train_index], X[test_index]
y_train, y_test = y[train_index], y[test_index]

X_test_scaled = scaler.transform(X_test)
X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32)
y_test_tensor = torch.tensor(label_encoder.transform(y_test), dtype=torch.long)

# Cross-validation setup (Stratified K-fold)
skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
train_losses = []
train_accuracies = []
val_accuracies = []
fold_times = []

class CNN(nn.Module):
    def __init__(self, input_dim, num_class):
        super(CNN, self).__init__()
        # First convolution layer
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=32, kernel_size=3, padding=1)
        self.avg_pool1 = nn.AvgPool1d(kernel_size=2, stride=2)
        # Second convolution layer
        self.conv2 = nn.Conv1d(in_channels=32, out_channels=128, kernel_size=3, padding=1)
        self.avg_pool2 = nn.AvgPool1d(kernel_size=2, stride=2)

        # Calculate pooled dimension after convolution and pooling
        pooled_dim = 128 * (input_dim // 4)
        self.fc1 = nn.Linear(pooled_dim, 128)
        self.fc2 = nn.Linear(128, 32) 
        self.fc3 = nn.Linear(32, num_class) 

    def forward(self, x):
        x = x.unsqueeze(1)  
        x = self.conv1(x)
        x = self.avg_pool1(x)
        x = self.conv2(x)
        x = self.avg_pool2(x)
        x = x.view(x.size(0), -1)  
        x = self.fc1(x)
        x = self.fc2(x)
        x = self.fc3(x)
        return x

# Training function
def train_fold(X_train_tensor, y_train_tensor, model, criterion, optimizer, num_epochs):
    # Start time for the fold
    start_time = time.time()

    fold_losses = []
    fold_accuracies = []

    for epoch in range(num_epochs):
        model.train()
        optimizer.zero_grad()
        outputs = model(X_train_tensor)
        loss = criterion(outputs, y_train_tensor)
        loss.backward()
        optimizer.step()

        # Calculate training accuracy
        _, predicted = torch.max(outputs, 1)
        correct = (predicted == y_train_tensor).sum().item()
        accuracy = correct / y_train_tensor.size(0)
        
        fold_losses.append(loss.item())
        fold_accuracies.append(accuracy)

    # End time for the fold
    end_time = time.time()

    # Calculate total time taken for the fold
    fold_time = end_time - start_time
    return fold_time, fold_losses, fold_accuracies

# Cross-validation loop
best_model = None
best_val_accuracy = 0.0
best_fold = -1

for fold, (train_index, val_index) in enumerate(skf.split(X_scaled, y_encoded)):
    print(f"Training fold {fold + 1}")
    
    # Prepare data for this fold
    X_train_fold, X_val_fold = X_scaled[train_index], X_scaled[val_index]
    y_train_fold, y_val_fold = y_encoded[train_index], y_encoded[val_index]

    # Convert to PyTorch tensors
    X_train_tensor = torch.tensor(X_train_fold, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train_fold, dtype=torch.long)
    X_val_tensor = torch.tensor(X_val_fold, dtype=torch.float32)
    y_val_tensor = torch.tensor(y_val_fold, dtype=torch.long)
    
    # Model, loss function, and optimizer
    model = CNN(input_dim=X_train_tensor.shape[1], num_class=len(np.unique(y_encoded)))
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.005)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    
    # Train fold
    fold_time, fold_losses, fold_accuracies = train_fold(X_train_tensor, y_train_tensor, model, criterion, optimizer, num_epochs=50)
    fold_times.append(fold_time)

    # Track fold losses and accuracies
    train_losses.append(fold_losses)
    train_accuracies.append(fold_accuracies)

    # Validation loop
    model.eval()
    val_accuracies_fold = []
    for epoch in range(100):
        with torch.no_grad():
            val_outputs = model(X_val_tensor)
            _, val_pred = torch.max(val_outputs, 1)
            correct_val = (val_pred == y_val_tensor).sum().item()
            val_accuracy = correct_val / y_val_tensor.size(0)
            val_accuracies_fold.append(val_accuracy)

    val_accuracies.append(val_accuracies_fold)

    # Track the best model based on validation accuracy
    if val_accuracies_fold[-1] > best_val_accuracy:
        best_val_accuracy = val_accuracies_fold[-1]
        best_model = model
        best_fold = fold

    print(f"Validation accuracy for the fold {fold + 1}: {val_accuracies_fold[-1]:.4f}")
    print(f"Fold {fold + 1} training time: {fold_time:.2f} seconds")
    
    scheduler.step()

plt.figure(figsize=(10, 6))
for fold_num, fold_loss in enumerate(train_losses, 1):
    plt.plot(fold_loss, label=f"Fold {fold_num} Loss")
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Loss Curves of Each Fold')
plt.legend()
plt.show()

plt.figure(figsize=(10, 6))
for fold_num, fold_accuracy in enumerate(train_accuracies, 1):
    plt.plot(fold_accuracy, label=f"Fold {fold_num} Training Accuracy")
plt.xlabel('Epoch')
plt.ylabel('Training Accuracy')
plt.title('Training and Validation Accuracy Curves of Each Fold')
plt.legend()
plt.show()

print(f"Evaluating best model from fold {best_fold + 1}")

best_model.eval()
with torch.no_grad():
    test_outputs = best_model(X_test_tensor)
    _, test_pred = torch.max(test_outputs, 1)
    test_accuracy = (test_pred == y_test_tensor).sum().item() / y_test_tensor.size(0)

print(f"Test Accuracy: {test_accuracy:.3f}")

y_pred = label_encoder.inverse_transform(test_pred.cpu().numpy())
classification_report_result = classification_report(y_test, y_pred, digits=3, zero_division=0)
print(classification_report_result)

cm = confusion_matrix(y_test, y_pred)
cm_display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=label_encoder.classes_)
cm_display.plot()
plt.title('Confusion Matrix For the Test Set')
plt.show()

y_test_binarized = label_binarize(y_test, classes=label_encoder.classes_)
y_pred_binarized = label_binarize(y_pred, classes=label_encoder.classes_)

fpr = {}
tpr = {}
roc_auc = {}

for i in range(len(label_encoder.classes_)):
    fpr[i], tpr[i], _ = roc_curve(y_test_binarized[:, i], y_pred_binarized[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

plt.figure(figsize=(10, 6))
for i in range(len(label_encoder.classes_)):
    plt.plot(fpr[i], tpr[i], label=f'ROC curve of {class_names[i]} (area = {roc_auc[i]:.2f})')

plt.plot([0, 1], [0, 1], 'k--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic for Multi-class Data')
plt.legend(loc="lower right")
plt.show()

X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
explainer = shap.DeepExplainer(best_model, X_train_tensor)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
shap_values = explainer.shap_values(X_test_tensor)
shap_values_explainer = explainer(X_test_tensor)

feature_importances_ori = np.abs(shap_values).mean(0)  
feature_importances = np.mean(feature_importances_ori, axis=1)
top_indices = np.argsort(feature_importances)[::-1][:15] 

print("top 15 Raman shifts and their rank：")
for rank, idx in enumerate(top_indices, start=1):
    print(f"Rank {rank}: {feature_names[idx]} with SHAP value {feature_importances[idx]}")
