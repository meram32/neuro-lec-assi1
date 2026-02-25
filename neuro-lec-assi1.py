import numpy as np

def tanh(x):
    return np.tanh(x)

X = np.array([0.1, 0.2]) 

w1 = np.random.uniform(-0.5, 0.5, (2, 2)) 
w2 = np.random.uniform(-0.5, 0.5, (2, 1)) 

b1 = 0.5
b2 = 0.7


net_h = np.dot(X, w1) + b1
out_h = tanh(net_h)

net_o = np.dot(out_h, w2) + b2
out_o = tanh(net_o)

print("--- Network Configuration ---")
print(f"Random Weights (Hidden):\n{w1}")
print(f"Random Weights (Output):\n{w2}")
print("-" * 30)
print(f"Final Output of the Network: {out_o[0]}")