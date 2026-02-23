import numpy as np

# tanh activation function
def tanh(x):
    return np.tanh(x)

# inputs (تقدر تغيرهم)
i1 = 0.05
i2 = 0.10

# bias
b1 = 0.5
b2 = 0.7

# random weights in range [-0.5, 0.5]
np.random.seed(0)  # عشان نفس النتائج كل مرة (اختياري)

# weights input -> hidden
w1 = np.random.uniform(-0.5, 0.5)
w2 = np.random.uniform(-0.5, 0.5)
w3 = np.random.uniform(-0.5, 0.5)
w4 = np.random.uniform(-0.5, 0.5)

# weights hidden -> output
w5 = np.random.uniform(-0.5, 0.5)
w6 = np.random.uniform(-0.5, 0.5)
w7 = np.random.uniform(-0.5, 0.5)
w8 = np.random.uniform(-0.5, 0.5)

# ---- Forward Pass ----

# hidden layer
net_h1 = i1*w1 + i2*w2 + b1
net_h2 = i1*w3 + i2*w4 + b1

h1 = tanh(net_h1)
h2 = tanh(net_h2)

# output layer
net_o1 = h1*w5 + h2*w6 + b2
net_o2 = h1*w7 + h2*w8 + b2

o1 = tanh(net_o1)
o2 = tanh(net_o2)

# print output
print("Output o1 =", o1)
print("Output o2 =", o2)