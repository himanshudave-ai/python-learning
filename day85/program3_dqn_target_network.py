
import numpy as np
import matplotlib.pyplot as plt

# STEP 1: Initialize Parameters
np.random.seed(42)

input_size = 4
hidden_size = 16
output_size = 2
learning_rate = 0.01
episodes = 500
target_update_frequency = 25

# STEP 2: Initialize Online Network
W1 = np.random.randn(input_size, hidden_size) * 0.1
b1 = np.zeros((1, hidden_size))

W2 = np.random.randn(hidden_size, output_size) * 0.1
b2 = np.zeros((1, output_size))

# STEP 3: Initialize Target Network
target_W1 = W1.copy()
target_b1 = b1.copy()
target_W2 = W2.copy()
target_b2 = b2.copy()

# STEP 4: Define Forward Pass
def forward(states, w1, b1, w2, b2):
    hidden = np.maximum(0, np.dot(states, w1) + b1)
    q_values = np.dot(hidden, w2) + b2
    return q_values

# STEP 5: Simulate Training and Target Updates
states = np.random.rand(200, input_size)
targets = np.random.rand(200, output_size) * 10

loss_history = []
update_history = []

for episode in range(episodes):

    # Online Network Prediction
    hidden = np.maximum(0, np.dot(states, W1) + b1)
    predictions = np.dot(hidden, W2) + b2

    # Calculate Loss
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

    # Update Online Network
    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2
    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1

    # Periodically Synchronize Target Network
    if (episode + 1) % target_update_frequency == 0:
        target_W1 = W1.copy()
        target_b1 = b1.copy()
        target_W2 = W2.copy()
        target_b2 = b2.copy()

        update_history.append(episode + 1)

# STEP 6: Compare Online and Target Networks
online_q = forward(states[:5], W1, b1, W2, b2)
target_q = forward(
    states[:5],
    target_W1,
    target_b1,
    target_W2,
    target_b2
)

print("DQN TARGET NETWORK RESULTS")
print("------------------------------")
print("Training Episodes:", episodes)
print("Target Update Frequency:", target_update_frequency)
print("Total Target Updates:", len(update_history))
print("Final Training Loss:", round(loss_history[-1], 6))

print("\nOnline Network Q-Values:")
print(np.round(online_q, 3))

print("\nTarget Network Q-Values:")
print(np.round(target_q, 3))

print("\nTarget Update Episodes:")
print(update_history)

# STEP 7: Visualize Training Loss
plt.figure(figsize=(9, 5))
plt.plot(loss_history)
plt.title("DQN Online Network Training Loss")
plt.xlabel("Episode")
plt.ylabel("Mean Squared Error")
plt.grid(True)
plt.tight_layout()
plt.show()

# STEP 8: Visualize Target Updates
plt.figure(figsize=(9, 5))
plt.scatter(
    update_history,
    range(1, len(update_history) + 1),
    s=50
)
plt.title("Target Network Synchronization")
plt.xlabel("Training Episode")
plt.ylabel("Target Update Number")
plt.grid(True)
plt.tight_layout()
plt.show()

print("\nDQN Target Network Completed Successfully!")
