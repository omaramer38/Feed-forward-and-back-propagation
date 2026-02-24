import numpy as np


def tanh(x):
    return np.tanh(x)

x1 = 0.05
x2 = 0.10
inputs = np.array([x1, x2])
b1 = 0.5
b2 = 0.7

np.random.seed(1)  

W1 = np.random.uniform(-0.5, 0.5, (2, 2)) 
W2 = np.random.uniform(-0.5, 0.5, (2, 2)) 


net_h = np.dot(inputs, W1) + b1
out_h = tanh(net_h)

net_o = np.dot(out_h, W2) + b2
out_o = tanh(net_o)

print("inputs are:", inputs)
print("weights input:\n", W1)
print("weights Hidden (output):\n", W2)
print("hidden layer output:", out_h)
print("final output of network:", out_o)