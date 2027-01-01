
import numpy as np
import random
from collections import deque

# STEP 1: Define Experience Replay Buffer
class ReplayBuffer:

    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    # STEP 2: Store Experience
    def add(self, state, action, reward, next_state, done):
        experience = (
            state,
            action,
            reward,
            next_state,
            done
        )
        self.buffer.append(experience)

    # STEP 3: Random Batch Sampling
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)

        states = np.array([e[0] for e in batch])
        actions = np.array([e[1] for e in batch])
        rewards = np.array([e[2] for e in batch])
        next_states = np.array([e[3] for e in batch])
        dones = np.array([e[4] for e in batch])

        return states, actions, rewards, next_states, dones

    def __len__(self):
        return len(self.buffer)


# STEP 4: Initialize Replay Buffer
buffer = ReplayBuffer(capacity=1000)

# STEP 5: Generate Sample Experiences
for i in range(200):

    state = np.random.rand(4)
    action = random.randint(0, 1)
    reward = random.uniform(-1, 10)
    next_state = np.random.rand(4)
    done = random.choice([True, False])

    buffer.add(
        state,
        action,
        reward,
        next_state,
        done
    )

# STEP 6: Sample Random Mini-Batch
batch_size = 32

states, actions, rewards, next_states, dones = buffer.sample(batch_size)

# STEP 7: Display Results
print("DQN EXPERIENCE REPLAY RESULTS")
print("--------------------------------")

print("Buffer Capacity:", buffer.buffer.maxlen)
print("Total Stored Experiences:", len(buffer))
print("Sample Batch Size:", batch_size)

print("\nSample Data Shapes:")
print("States:", states.shape)
print("Actions:", actions.shape)
print("Rewards:", rewards.shape)
print("Next States:", next_states.shape)
print("Done Flags:", dones.shape)

print("\nSample Actions:", actions[:10])
print("Sample Rewards:", np.round(rewards[:10], 2))
print("Sample Done Flags:", dones[:10])

print("\nExperience Replay Buffer Completed Successfully!")
