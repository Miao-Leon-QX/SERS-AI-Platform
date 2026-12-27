import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, classification_report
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
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted
from sklearn.utils.multiclass import unique_labels
from sklearn.model_selection import GridSearchCV
import shap
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.cm import ScalarMappable
from mpl_toolkits.axes_grid1 import make_axes_locatable
from sklearn.preprocessing import StandardScaler
import matplotlib.cm as cm
import matplotlib.colors as mcolors

class ANN(nn.Module):
    def __init__(self, input_features, hidden_layers, num_classes, activation='relu'):
        super(ANN, self).__init__()
        layers = []
        
        if activation == 'relu':
            activation_fn = nn.ReLU()
        elif activation == 'tanh':
            activation_fn = nn.Tanh()
        elif activation == 'sigmoid':
            activation_fn = nn.Sigmoid()
        else:
            raise ValueError("Unsupported activation function")
        
        prev_size = input_features
        for hidden_size in hidden_layers:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(activation_fn)
            prev_size = hidden_size
            
        layers.append(nn.Linear(prev_size, num_classes))
        
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)

class PyTorchClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, hidden_layers=(128, 256, 64), activation='relu', learning_rate=0.001, 
                 batch_size=32, epochs=100, optimizer='adam', device='cpu'):
        self.hidden_layers = hidden_layers
        self.activation = activation
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.optimizer = optimizer
        self.device = device
        
    def fit(self, X, y):
        X, y = check_X_y(X, y)
        
        self.classes_ = unique_labels(y)
        self.n_classes_ = len(self.classes_)
        self.n_features_ = X.shape[1]
        
        self.label_encoder_ = LabelEncoder()
        y_encoded = self.label_encoder_.fit_transform(y)

        X_tensor = torch.tensor(X, dtype=torch.float32, device=self.device)
        y_tensor = torch.tensor(y_encoded, dtype=torch.long, device=self.device)
        
        self.model_ = ANN(
            input_features=self.n_features_,
            hidden_layers=self.hidden_layers,
            num_classes=self.n_classes_,
            activation=self.activation
        ).to(self.device)
        
        criterion = nn.CrossEntropyLoss()
        
        if self.optimizer == 'adam':
            optimizer = optim.Adam(self.model_.parameters(), lr=self.learning_rate)
        elif self.optimizer == 'sgd':
            optimizer = optim.SGD(self.model_.parameters(), lr=self.learning_rate)
        elif self.optimizer == 'rmsprop':
            optimizer = optim.RMSprop(self.model_.parameters(), lr=self.learning_rate)
        else:
            raise ValueError("Unsupported optimizer")
        
        dataset = torch.utils.data.TensorDataset(X_tensor, y_tensor)
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        
        for epoch in range(self.epochs):
            self.model_.train()
            running_loss = 0.0
            correct = 0
            total = 0
            
            for inputs, labels in dataloader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model_(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                
                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
            
        
        return self
        
    def predict(self, X):

        check_is_fitted(self)
        X = check_array(X)
        X_tensor = torch.tensor(X, dtype=torch.float32, device=self.device)
        
        self.model_.eval()
        with torch.no_grad():
            outputs = self.model_(X_tensor)
            _, predicted = outputs.max(1)
        
        return self.label_encoder_.inverse_transform(predicted.cpu().numpy())
    
    def predict_proba(self, X):
        check_is_fitted(self)
        X = check_array(X)
        X_tensor = torch.tensor(X, dtype=torch.float32, device=self.device)
        
        self.model_.eval()
        with torch.no_grad():
            outputs = self.model_(X_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
        
        return probabilities.cpu().numpy()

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

param_grid = {
    'hidden_layers': [(128, 256), (128, 256, 64), (256, 128, 64), (128, 64)],  
    'learning_rate': [0, 0.01, 0.05, 0.1, 0.5, 1],  
    'activation': ['relu', 'tanh'], 
    'optimizer': ['adam', 'rmsprop']  
}

grid_search = GridSearchCV(
    estimator=PyTorchClassifier(device='cpu'), 
    param_grid=param_grid,
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
    scoring='accuracy',
    n_jobs=1,  
    verbose=3
)

grid_search.fit(X_scaled, y)

print("best parameter:", grid_search.best_params_)
print("best score:", grid_search.best_score_)

best_model = grid_search.best_estimator_
y_pred = best_model.predict(X_scaled)

print("prediction outcome:")
print(classification_report(y, y_pred, digits=3, zero_division=0)) 
