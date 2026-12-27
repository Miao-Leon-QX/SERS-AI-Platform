import pandas as pd
import numpy as np
from sklearn import svm
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
from sklearn.utils import Bunch
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import time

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

# Define the function to train and predict using the quadratic kernel
def train_and_predict(i):
    try:
        # Define the quadratic kernel with the parameter i
        def quadratic_kernel_i(X, Y=None):
            if Y is None:
                Y = X
            X = np.atleast_2d(X)
            Y = np.atleast_2d(Y)
            if X.shape[1] != Y.shape[1]:
                raise ValueError("X and Y must have the same number of features.")
            K = (X @ Y.T + i) ** 2
            return K
        
        # Create and train the SVM classifier with the custom kernel
        svm_clf = svm.SVC(kernel=quadratic_kernel_i, probability=True, max_iter=100000)
        svm_clf.fit(X_train, y_train)
        y_pred = svm_clf.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print(f"Accuracy for i={i}: {accuracy:.3f}")
        return i, accuracy
    
    except Exception as e:
        print(f"Error for i={i}: {e}")
        return i, None

# Defining the optimization range
i_values = (
    list(range(-15, 0, 1)) +  
    [0] +  
    [0.000001, 0.00001, 0.0001, 0.001, 0.01, 0.1, 0.5] +  
    list(range(1, 50, 1)) +  
    list(range(50, 501, 5))  
)
i_values = [float(x) for x in i_values]
results = []

# Using ThreadPoolExecutor with a timeout for each i value
def execute_with_timeout(i):
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(train_and_predict, i)
        try:
            # Set timeout to 60 seconds (adjust as needed)
            result = future.result(timeout=60)
            return result
        except TimeoutError:
            print(f"Timeout for i={i}")
            return i, None  # Skip and mark as None in case of timeout
        except Exception as e:
            print(f"Error occurred for i={i}: {e}")
            return i, None  # Handle any other exceptions gracefully

# Loop through the i values and execute with timeout
for i in i_values:
    result = execute_with_timeout(i)
    results.append(result)

# Convert results to DataFrame
results_df = pd.DataFrame(results, columns=['i', 'Accuracy'])
print(results_df)

# Extract 'i' values and accuracy from the DataFrame
i_values = results_df['i']
accuracy_values = results_df['Accuracy']
