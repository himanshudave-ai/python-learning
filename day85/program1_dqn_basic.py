
import numpy as np
import matplotlib.pyplot as plt

# STEP 1: Set Random Seed
np.random.seed(42)

# STEP 2: Define Neural Network Architecture
input_size = 4
hidden_size = 16
output_size = 2

# Initialize Weights and Biases
W1 = np.random.randn(input_size, hidden_size) * 0.1
b1 = np.zeros((1, hidden_size))

W2 = np.random.randn(hidden_size, output_size) * 0.1
b2 = np.zeros((1, output_size))

# STEP 3: Define ReLU Activation
def relu(x):
    return np.maximum(0, x)

# STEP 4: Forward Pass
def predict_q_values(state):
    hidden = relu(np.dot(state, W1) + b1)
    q_values = np.dot(hidden, W2) + b2
    return q_values

# STEP 5: Generate Sample States and Targets
states = np.random.rand(200, input_size)
targets = np.column_stack([
    states[:, 0] * 10 + states[:, 1] * 5,
    states[:, 2] * 8 + states[:, 3] * 6
])

# STEP 6: Train Neural Network
learning_rate = 0.01
epochs = 500
loss_history = []

for epoch in range(epochs):

    # Forward Pass
    hidden = relu(np.dot(states, W1) + b1)
    predictions = np.dot(hidden, W2) + b2

    # Calculate Mean Squared Error
    error = predictions - targets
    loss = np.mean(error ** 2)
    loss_history.append(loss)

    # Backpropagation
    d_output = (2 / error.size) * error

    dW2 = np.dot(hidden.T, d_output)
    db2 = np.sum(d_output, axis=0, keepdims=True)

    d_hidden = np.dot(d_output, W2.T)
    d_hidden[hidden <= 0] = 0

    dW1 = np.dot(states.T, d_hidden)
    db1 = np.sum(d_hidden, axis=0, keepdims=True)

    # Update Parameters
    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2
    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1

# STEP 7: Display Predictions
sample_states = states[:5]
predicted_q = predict_q_values(sample_states)

print("BASIC DEEP Q-NETWORK RESULTS")
print("----------------------------")
print("Input State Shape:", states.shape)
print("Output Q-Value Shape:", predictions.shape)
print("\nSample Predicted Q-Values:")
print(predicted_q)
print("\nFinal Training Loss:", round(loss_history[-1], 6))

# STEP 8: Plot Training Loss
plt.figure(figsize=(9, 5))
plt.plot(loss_history)
plt.title("Basic DQN Neural Network Training")
plt.xlabel("Epoch")
plt.ylabel("Mean Squared Error")
plt.grid(True)
plt.tight_layout()
plt.show()

print("\nBasic DQN Neural Network Completed Successfully!")
