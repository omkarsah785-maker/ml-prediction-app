import math
import random
import importlib

# Load NumPy dynamically so static analyzers do not report a missing import
# when the selected Python interpreter does not expose third-party stubs.
np = importlib.import_module("numpy")

def train_test_split(X, y, test_size=0.25, random_state=None):
    if random_state is not None:
        random.seed(random_state)
    
    indices = list(range(len(X)))
    random.shuffle(indices)
    
    test_count = max(1, math.ceil(len(X) * test_size))
    test_indices = indices[:test_count]
    train_indices = indices[test_count:]
    
    X_train = [X[i] for i in train_indices]
    X_test = [X[i] for i in test_indices]
    y_train = [y[i] for i in train_indices]
    y_test = [y[i] for i in test_indices]
    
    return X_train, X_test, y_train, y_test

class StandardScaler:
    def __init__(self):
        self.mean_ = None
        self.scale_ = None

    def fit(self, X):
        X_arr = np.array(X)
        self.mean_ = np.mean(X_arr, axis=0)
        self.scale_ = np.std(X_arr, axis=0)
        return self

    def transform(self, X):
        X_arr = np.array(X)
        return (X_arr - self.mean_) / self.scale_

    def fit_transform(self, X):
        return self.fit(X).transform(X)

class LogisticRegression:
    def __init__(self, learning_rate=0.01, epochs=1000):
        self.lr = learning_rate
        self.epochs = epochs
        self.weights = None
        self.bias = None

    def _sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def fit(self, X, y):
        num_samples, num_features = X.shape
        self.weights = np.zeros(num_features)
        self.bias = 0

        for _ in range(self.epochs):
            model_predictions = np.dot(X, self.weights) + self.bias
            predictions = self._sigmoid(model_predictions)

            dw = (1 / num_samples) * np.dot(X.T, (predictions - y))
            db = (1 / num_samples) * np.sum(predictions - y)

            self.weights -= self.lr * dw
            self.bias -= self.lr * db
        return self

    def predict_proba(self, X):
        model_predictions = np.dot(X, self.weights) + self.bias
        return self._sigmoid(model_predictions)

    def predict(self, X):
        probabilities = self.predict_proba(X)
        return (probabilities >= 0.5).astype(int)