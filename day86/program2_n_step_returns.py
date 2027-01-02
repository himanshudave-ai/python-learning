import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

# STEP 1: Generate Rewards
rewards = np.random.uniform(1, 10, 100)

gamma = 0.95
n_values = [1, 3, 5, 10]

# STEP 2: Calculate N-Step Returns
def calculate_n_step_return(rewards, n, gamma):
    returns = []

    for start in range(len(rewards) - n + 1):
        total = 0

        for step in range(n):
            total += (gamma ** step) * rewards[start + step]

        returns.append(total)

    return np.array(returns)


# STEP 3: Calculate Returns
results = {}

for n in n_values:
    results[n] = calculate_n_step_return(
        rewards, n, gamma
    )


# STEP 4: Display Results
print("N-STEP RETURN ANALYSIS")
print("----------------------")

for n in n_values:
    print(
        f"{n}-Step Mean Return:",
        round(results[n].mean(), 4)
    )


# STEP 5: Visualize Returns
plt.figure(figsize=(10, 5))

for n in n_values:
    plt.plot(
        results[n][:50],
        label=f"{n}-Step Return"
    )

plt.title("Comparison of N-Step Returns")
plt.xlabel("Starting Position")
plt.ylabel("Discounted Return")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

print("\nN-Step Return Analysis Completed Successfully!")
