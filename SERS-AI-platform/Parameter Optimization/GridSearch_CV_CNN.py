import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted
from sklearn.utils.multiclass import unique_labels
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
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import StandardScaler, LabelEncoder
import time

class CNN(nn.Module):
    def __init__(self, input_dim, num_classes, num_filters=(32, 128), kernel_size=3, activation='relu', pooling='avg'):
        super(CNN, self).__init__()
        
        if activation == 'relu':
            self.activation = nn.ReLU()
        elif activation == 'tanh':
            self.activation = nn.Tanh()
        elif activation == 'leaky_relu':
            self.activation = nn.LeakyReLU()
        else:
            raise ValueError("Unsupported activation function")
        
        if pooling == 'avg':
            Pooling = nn.AvgPool1d
        elif pooling == 'max':
            Pooling = nn.MaxPool1d
        else:
            raise ValueError("Unsupported pooling type")
            
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=num_filters[0], kernel_size=kernel_size, padding=1)
        self.pool1 = Pooling(kernel_size=2, stride=2)
        self.conv2 = nn.Conv1d(in_channels=num_filters[0], out_channels=num_filters[1], kernel_size=kernel_size, padding=1)
        self.pool2 = Pooling(kernel_size=2, stride=2)
        
        pooled_dim = num_filters[1] * (input_dim // 4)
        
        self.fc1 = nn.Linear(pooled_dim, 128)
        self.fc2 = nn.Linear(128, 32)
        self.fc3 = nn.Linear(32, num_classes)

    def forward(self, x):
        x = x.unsqueeze(1)  
        x = self.activation(self.conv1(x))
        x = self.pool1(x)
        x = self.activation(self.conv2(x))
        x = self.pool2(x)
        x = x.view(x.size(0), -1) 
        x = self.activation(self.fc1(x))
        x = self.activation(self.fc2(x))
        x = self.fc3(x)
        return x

class CNNSklearnWrapper(BaseEstimator, ClassifierMixin):
    def __init__(self, input_dim=None, num_classes=None, num_filters=(32, 128), kernel_size=3, 
                 activation='relu', pooling='avg', learning_rate=0.001, optimizer='adam', 
                 epochs=50, scheduler_step_size=10, scheduler_gamma=0.5, device='cpu'):
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.num_filters = num_filters
        self.kernel_size = kernel_size
        self.activation = activation
        self.pooling = pooling
        self.learning_rate = learning_rate
        self.optimizer = optimizer
        self.epochs = epochs
        self.scheduler_step_size = scheduler_step_size
        self.scheduler_gamma = scheduler_gamma
        self.device = device
        
    def fit(self, X, y):
        X, y = check_X_y(X, y)
        
        self.classes_ = unique_labels(y)
        self.n_classes_ = len(self.classes_)
        self.n_features_ = X.shape[1]
        
        if self.input_dim is None:
            self.input_dim = self.n_features_
        if self.num_classes is None:
            self.num_classes = self.n_classes_
            
        self.label_encoder_ = LabelEncoder()
        y_encoded = self.label_encoder_.fit_transform(y)
        
        X_tensor = torch.tensor(X, dtype=torch.float32, device=self.device)
        y_tensor = torch.tensor(y_encoded, dtype=torch.long, device=self.device)
        
        self.model_ = CNN(
            input_dim=self.input_dim,
            num_classes=self.num_classes,
            num_filters=self.num_filters,
            kernel_size=self.kernel_size,
            activation=self.activation,
            pooling=self.pooling
        ).to(self.device)

        criterion = nn.CrossEntropyLoss()
        
        if self.optimizer == 'adam':
            optimizer = optim.Adam(self.model_.parameters(), lr=self.learning_rate)
        elif self.optimizer == 'rmsprop':
            optimizer = optim.RMSprop(self.model_.parameters(), lr=self.learning_rate)
        elif self.optimizer == 'sgd':
            optimizer = optim.SGD(self.model_.parameters(), lr=self.learning_rate, momentum=0.9)
        else:
            raise ValueError("Unsupported optimizer")
            
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=self.scheduler_step_size, gamma=self.scheduler_gamma)
        
        for epoch in range(self.epochs):
            self.model_.train()
            optimizer.zero_grad()
            outputs = self.model_(X_tensor)
            loss = criterion(outputs, y_tensor)
            loss.backward()
            optimizer.step()
            scheduler.step()
        
        return self
        
    def predict(self, X):
        check_is_fitted(self)
        
        X = check_array(X)
        X_tensor = torch.tensor(X, dtype=torch.float32, device=self.device)
        self.model_.eval()
        with torch.no_grad():
            outputs = self.model_(X_tensor)
            _, predicted = torch.max(outputs, 1)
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
X = A.values
y = B.values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

param_grid = {
    'num_filters': [(16,32), (16, 64), (32, 64), (32, 128), (64, 128)],  
    'kernel_size': [3, 5],  
    'activation': ['relu', 'leaky_relu'],  
    'learning_rate': [0, 0.001, 0.005, 0.01, 0.05, 0.1, 1],  
    'optimizer': ['adam', 'rmsprop'],  
    'scheduler_step_size': [5, 10, 15],  
    'scheduler_gamma': [0.5, 0.7]  
}

grid_search = GridSearchCV(
    estimator=CNNSklearnWrapper(input_dim=X_scaled.shape[1], num_classes=len(np.unique(y_encoded))),
    param_grid=param_grid,
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
    scoring='accuracy',
    n_jobs=1, 
    verbose=3
)

print("Starting GridSearchCV...")
start_time = time.time()
grid_search.fit(X_scaled, y_encoded)
end_time = time.time()

print(f"GridSearchCV time: {end_time - start_time:.2f}s")
print("best parameter:", grid_search.best_params_)
print("best score:", grid_search.best_score_)

best_model = grid_search.best_estimator_
y_pred = best_model.predict(X_scaled)

print("prediction outcome:")
print(classification_report(y_encoded, y_pred, digits=3, zero_division=0))
