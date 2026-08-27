import pickle

with open('logistic_regression_model.pkl', 'rb') as file:
    model = pickle.load(file)

print("MODEL DETAILS:")
print(model)

if hasattr(model, 'weights'):
    print("Model Weights:")
    print(model.weights)

if hasattr(model, 'bias'):
    print("Model Bias:")
    print(model.bias)