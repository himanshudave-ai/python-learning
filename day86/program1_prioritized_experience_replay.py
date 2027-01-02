import numpy as np
import matplotlib.pyplot as plt


class PrioritizedReplayBuffer:

    def __init__(self, capacity, alpha=0.6):
        self.capacity = capacity
        self.alpha = alpha
        self.buffer = []
        self.priorities = np.zeros(capacity)
        self.position = 0

    def add(self, experience):
        max_priority = (
            self.priorities.max()
            if len(self.buffer) > 0 else 1.0
        )

        if len(self.buffer) < self.capacity:
            self.buffer.append(experience)
        else:
            self.buffer[self.position] = experience

        self.priorities[self.position] = max_priority
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size, beta=0.4):

        priorities = self.priorities[:len(self.buffer)]

        scaled_priorities = priorities ** self.alpha
        probabilities = scaled_priorities / scaled_priorities.sum()

        indices = np.random.choice(
            len(self.buffer),
            batch_size,
            p=probabilities,
            replace=False
        )

        samples = [self.buffer[i] for i in indices]

        weights = (
            len(self.buffer) * probabilities[indices]
        ) ** (-beta)

        weights /= weights.max()

        return samples, indices, weights

    def update_priorities(self, indices, errors):

        for index, error in zip(indices, errors):
            self.priorities[index] = abs(error) + 1e-5


# STEP 1: Initialize Replay Buffer
np.random.seed(42)

buffer = PrioritizedReplayBuffer(capacity=100)

# STEP 2: Generate Experiences
for i in range(100):

    state = np.random.rand(4)
    action = np.random.randint(0, 2)
    reward = np.random.uniform(-1, 10)
    next_state = np.random.rand(4)
    done = np.random.choice([True, False])

    experience = (
        state, action, reward, next_state, done
    )

    buffer.add(experience)


# STEP 3: Sample High-Priority Experiences
batch_size = 16

samples, indices, weights = buffer.sample(
    batch_size=batch_size,
    beta=0.4
)

# STEP 4: Simulate TD Errors
td_errors = np.random.uniform(0.1, 5.0, batch_size)

# STEP 5: Update Priorities
buffer.update_priorities(indices, td_errors)

# STEP 6: Display Results
print("PRIORITIZED EXPERIENCE REPLAY RESULTS")
print("--------------------------------------")

print("Buffer Capacity:", buffer.capacity)
print("Stored Experiences:", len(buffer.buffer))
print("Batch Size:", batch_size)

print("\nSampled Experience Indices:")
print(indices)

print("\nImportance Sampling Weights:")
print(np.round(weights, 4))

print("\nUpdated TD Errors:")
print(np.round(td_errors, 4))

print("\nPrioritized Experience Replay Completed Successfully!")


# STEP 7: Visualize Priorities
plt.figure(figsize=(10, 5))

plt.bar(
    range(len(buffer.buffer)),
    buffer.priorities[:len(buffer.buffer)]
)

plt.title("Prioritized Experience Replay")
plt.xlabel("Experience Index")
plt.ylabel("Priority")
plt.grid(axis="y")

plt.tight_layout()
plt.show()