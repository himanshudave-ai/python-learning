
import numpy as np
import matplotlib.pyplot as plt

# STEP 1: Initialize Parameters
np.random.seed(42)

input_size = 4
hidden_size = 16
output_size = 2

learning_rate = 0.01
epochs = 300
clip_threshold = 1.0

# STEP 2: Generate Training Dataset
X = np.random.randn(200, input_size)
y = np.random.randn(200, output_size) * 5

# STEP 3: Initialize Network Parameters
W1 = np.random.randn(input_size, hidden_size) * 0.1
b1 = np.zeros((1, hidden_size))

W2 = np.random.randn(hidden_size, output_size) * 0.1
b2 = np.zeros((1, output_size))

loss_history = []
gradient_norm_history = []
clipped_norm_history = []

# STEP 4: Train Neural Network
for epoch in range(epochs):

    # Forward Pass
    z1 = np.dot(X, W1) + b1
    hidden = np.maximum(0, z1)

    predictions = np.dot(hidden, W2) + b2

    # Calculate Loss
    error = predictions - y
    loss = np.mean(error ** 2)

    loss_history.append(loss)

    # Backpropagation
    d_output = (2 / error.size) * error

    dW2 = np.dot(hidden.T, d_output)
    db2 = np.sum(d_output, axis=0, keepdims=True)

    d_hidden = np.dot(d_output, W2.T)
    d_hidden[z1 <= 0] = 0

    dW1 = np.dot(X.T, d_hidden)
    db1 = np.sum(d_hidden, axis=0, keepdims=True)

    # Calculate Global Gradient Norm
    gradients = [dW1, db1, dW2, db2]

    gradient_norm = np.sqrt(
        sum(np.sum(g ** 2) for g in gradients)
    )

    gradient_norm_history.append(gradient_norm)

    # STEP 5: Apply Global Gradient Clipping
    scale = min(
        1.0,
        clip_threshold / (gradient_norm + 1e-8)
    )

    clipped_gradients = [g * scale for g in gradients]

    clipped_norm = np.sqrt(
        sum(np.sum(g ** 2) for g in clipped_gradients)
    )

    clipped_norm_history.append(clipped_norm)

    dW1, db1, dW2, db2 = clipped_gradients

    # STEP 6: Update Parameters
    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1

    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2

# STEP 7: Display Results
print("DQN GRADIENT CLIPPING RESULTS")
print("--------------------------------")

print("Training Epochs:", epochs)
print("Gradient Clip Threshold:", clip_threshold)

print("Final Training Loss:", round(loss_history[-1], 6))

print(
    "Final Original Gradient Norm:",
    round(gradient_norm_history[-1], 6)
)

print(
    "Final Clipped Gradient Norm:",
    round(clipped_norm_history[-1], 6)
)

print(
    "Clipping Applied:",
    np.sum(np.array(gradient_norm_history) > clip_threshold),
    "times"
)

# STEP 8: Visualize Gradient Norms
plt.figure(figsize=(10, 5))

plt.plot(
    gradient_norm_history,
    label="Original Gradient Norm"
)

plt.plot(
    clipped_norm_history,
    label="Clipped Gradient Norm"
)

plt.axhline(
    y=clip_threshold,
    linestyle="--",
    label="Clipping Threshold"
)

plt.title("DQN Gradient Clipping Analysis")
plt.xlabel("Training Epoch")
plt.ylabel("Gradient Norm")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# STEP 9: Visualize Training Loss
plt.figure(figsize=(10, 5))

plt.plot(loss_history)

plt.title("Training Loss with Gradient Clipping")
plt.xlabel("Epoch")
plt.ylabel("Mean Squared Error")
plt.grid(True)
plt.tight_layout()
plt.show()

print("\nDQN Gradient Clipping Completed Successfully!")
