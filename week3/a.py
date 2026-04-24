import numpy as np

def train_test_split(X, y, test_size=0.2):
    """
    Split the dataset into training and testing sets without shuffling.

    Parameters:
    X (numpy array or list of lists): The feature matrix.
    y (numpy array or list): The target labels.
    test_size (float): The proportion of the dataset to include in the test split.

    Returns:
    X_train (numpy array): The training feature matrix.
    X_test (numpy array): The testing feature matrix.
    y_train (numpy array): The training labels.
    y_test (numpy array): The testing labels.
    """
    # Convert to numpy arrays for easier slicing
    X = np.array(X)
    y = np.array(y)

    # Calculate the index to split at
    split_index = int(len(X) * (1 - test_size))

    # Split the dataset into training and testing sets without shuffling
    X_train = X[:split_index]
    X_test = X[split_index:]
    y_train = y[:split_index]
    y_test = y[split_index:]

    return X_train, X_test, y_train, y_test


# Example Usage
X = [[1, 2], [3, 4], [5, 6], [7, 8]]
y = [0, 1, 0, 1]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25)

# Print the result
print("X_train:", X_train)
print("X_test:", X_test)
print("y_train:", y_train)
print("y_test:", y_test)

def test_basic_split():
    X = [[1, 2], [3, 4], [5, 6], [7, 8]]
    y = [0, 1, 0, 1]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25)
    
    # Check if the correct number of samples is in the train and test sets
    assert len(X_train) == 3, f"Expected 3 training samples, got {len(X_train)}"
    assert len(X_test) == 1, f"Expected 1 test sample, got {len(X_test)}"
    assert len(y_train) == 3, f"Expected 3 training labels, got {len(y_train)}"
    assert len(y_test) == 1, f"Expected 1 test label, got {len(y_test)}"
    
    print("Basic split test passed.")

test_basic_split()

def test_empty_dataset():
    X = []
    y = []
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25)
    
    # Check if the splits are empty
    assert len(X_train) == 0, f"Expected 0 training samples, got {len(X_train)}"
    assert len(X_test) == 0, f"Expected 0 test samples, got {len(X_test)}"
    assert len(y_train) == 0, f"Expected 0 training labels, got {len(y_train)}"
    assert len(y_test) == 0, f"Expected 0 test labels, got {len(y_test)}"
    
    print("Empty dataset test passed.")

test_empty_dataset()

def test_different_test_size():
    X = [[1, 2], [3, 4], [5, 6], [7, 8]]
    y = [0, 1, 0, 1]
    
    # Test with 50% test size
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5)
    assert len(X_test) == 2, f"Expected 2 test samples, got {len(X_test)}"
    
    # Test with 25% test size
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25)
    assert len(X_test) == 1, f"Expected 1 test sample, got {len(X_test)}"
    
    print("Different test_size values test passed.")

test_different_test_size()

from sklearn.datasets import load_iris

data = load_iris()
X = data.data
y = data.target

def test_real_dataset():
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)
    
    # Check the size of the train and test sets
    assert len(X_train) == 105, f"Expected 105 training samples, got {len(X_train)}"
    assert len(X_test) == 45, f"Expected 45 test samples, got {len(X_test)}"
    
    print("Real dataset test passed.")

test_real_dataset()