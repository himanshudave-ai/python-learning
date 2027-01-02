import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

# STEP 1: Initialize Network Parameters
online_weights = np.random.randn(20)
target_weights = np.zeros(20)

tau = 0.05
updates = 100

distances = []

# STEP 2: Perform Soft Updates
for step in range(updates):

    # Simulate online network learning
    online_weights += np.random.randn(20) * 0.02

    # Polyak averaging
    target_weights = (
        tau * online_weights
        + (1 - tau) * target_weights
    )

    distance = np.linalg.norm(
        online_weights - target_weights
    )

    distances.append(distance)


# STEP 3: Display Results
print("SOFT TARGET NETWORK UPDATE RESULTS")
print("----------------------------------")

print("Total Updates:", updates)
print("Tau:", tau)

print(
    "Final Parameter Distance:",
    round(distances[-1], 6)
)

print(
    "Initial Parameter Distance:",
    round(distances[0], 6)
)

# STEP 4: Visualize Synchronization
plt.figure(figsize=(10, 5))

plt.plot(distances)

plt.title("Soft Target Network Synchronization")
plt.xlabel("Update Step")
plt.ylabel("Parameter Distance")
plt.grid(True)
plt.tight_layout()
plt.show()

print("\nSoft Target Updates Completed Successfully!")