import numpy as np
import matplotlib.pyplot as plt

# 1. Simple Multi-Objective Environment
class DeepSeaTreasure:
    def __init__(self):
        # Treasures at different distances (dist, value)
        self.treasures = [(1, 1), (3, 15), (5, 80)] 
        self.state = 0  # Distance traveled

    def step(self, action):
        # Action 0: Quit/Surface (End Episode), Action 1: Dive deeper
        if action == 0:
            # Check if we are at a treasure location
            value = next((val for dist, val in self.treasures if dist == self.state), 0)
            return self.state, [value, -self.state], True  # [Treasure, Time Cost]
        else:
            self.state += 1
            return self.state, [0, 0], False

# 2. Q-Learning Agent with Linear Scalarization
def train_agent(w_treasure, w_time, episodes=500):
    q_table = {} # Simple Dict Q-table
    alpha, gamma, epsilon = 0.1, 0.9, 0.1
    
    for _ in range(episodes):
        env = DeepSeaTreasure()
        done = False
        while not done:
            state = env.state
            if state not in q_table: q_table[state] = [0.0, 0.0]
            
            # Epsilon-greedy action
            if np.random.rand() < epsilon:
                action = np.random.choice([0, 1])
            else:
                action = np.argmax(q_table[state])
            
            next_state, reward_vec, done = env.step(action)
            
            # SCALARIZATION: The Magic Step
            scalar_reward = (w_treasure * reward_vec[0]) + (w_time * reward_vec[1])
            
            # Standard Q-Update
            if next_state not in q_table: q_table[next_state] = [0.0, 0.0]
            best_next = np.max(q_table[next_state])
            q_table[state][action] += alpha * (scalar_reward + gamma * best_next - q_table[state][action])
            
    # Evaluation run to see what the agent actually does
    env = DeepSeaTreasure()
    total_r = [0, 0]
    while True:
        action = np.argmax(q_table.get(env.state, [0, 0]))
        _, r, done = env.step(action)
        total_r = [x + y for x, y in zip(total_r, r)]
        if done: break
    return total_r

# 3. Run for different preferences (weights)
results = []
weights = [(1.0, 0.0), (0.7, 0.3), (0.1, 0.9)] # Focusing on Treasure vs Time

print("Training policies...")
for w_t, w_time in weights:
    res = train_agent(w_t, w_time)
    results.append(res)
    print(f"Weights ({w_t}, {w_time}) -> Result: Treasure={res[0]}, Cost={res[1]}")

# 4. Visualization (Pareto Front)
treasures, costs = zip(*results)
plt.scatter(costs, treasures)
plt.xlabel("Time Cost (Negative)")
plt.ylabel("Treasure Value")
plt.title("Pareto Front: Speed vs. Greed")
plt.grid(True)
plt.show()