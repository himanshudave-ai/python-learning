import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

# STEP 1: Define Distributional Parameters
atoms = 51
actions = 3

v_min = -10
v_max = 10

support = np.linspace(v_min, v_max, atoms)

# STEP 2: Generate Action Probability Distributions
logits = np.random.randn(actions, atoms)

# Softmax
exp_values = np.exp(logits - logits.max(axis=1, keepdims=True))
probabilities = exp_values / exp_values.sum(
    axis=1, keepdims=True
)

# STEP 3: Calculate Expected Q-Values
q_values = np.sum(
    probabilities * support,
    axis=1
)

# STEP 4: Select Best Action
best_action = np.argmax(q_values)

# STEP 5: Display Results
print("DISTRIBUTIONAL DQN RESULTS")
print("--------------------------")

print("Number of Atoms:", atoms)
print("Number of Actions:", actions)

for action in range(actions):
    print(
        f"\nAction {action} Expected Q-Value:",
        round(q_values[action], 4)
    )

print("\nBest Action:", best_action)

# STEP 6: Visualize Distributions
plt.figure(figsize=(10, 5))

for action in range(actions):
    plt.plot(
        support,
        probabilities[action],
        label=f"Action {action}"
    )

plt.title("Distributional DQN: Return Distributions")
plt.xlabel("Return Support")
plt.ylabel("Probability")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

print("\nDistributional DQN Completed Successfully!")