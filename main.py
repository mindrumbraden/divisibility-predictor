#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Aug  1 17:32:29 2025

@author: bradenmindrum
"""

#%%

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import random_split, DataLoader, TensorDataset

#%%

n_digits = 10
divisibility = 5

N = 2**n_digits - 1

#%%

class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(n_digits, 10),
            nn.ReLU(),
            nn.Linear(10, 50),
            nn.ReLU(),
            nn.Linear(50, 10),
            nn.ReLU(),
            nn.Linear(10, 1)
        )

    def forward(self, x):
        return self.linear_relu_stack(x)
        return

#%%

# Create Dataset
def to_tensor(num_str):
    int_list = [int(char) for char in num_str]
    tensor = torch.tensor(int_list, dtype=torch.float32)
    return tensor

data_x = torch.stack([to_tensor(np.binary_repr(x, width=n_digits)) for x in range(0, N+1)])
data_y = torch.cat((
    torch.tensor([1]),
    torch.tensor([0 for x in range(divisibility-1)])), dim=0)[:N]
data_y = data_y.repeat(round(N / divisibility) + 1)[:N+1].view((N+1, 1)).float()

dataset = TensorDataset(data_x, data_y)
train_data, test_data = random_split(dataset, [0.8, 0.2],
                                     generator=torch.Generator().manual_seed(42))

batch_size = 32
train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_data, batch_size=1, shuffle=False)

#%%

model = NeuralNetwork()

num_epochs = 500
learning_rate = 0.01
#criterion = nn.BCEWithLogitsLoss()
criterion = torch.nn.BCEWithLogitsLoss(pos_weight = torch.tensor (5.0))
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

for epoch in range(num_epochs):
    for batch_idx, (features, labels) in enumerate(train_loader):
        outputs = model(features)
        loss = criterion(outputs, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if epoch % 100 == 0:
            print(f"Epoch {epoch}, Batch {batch_idx}, Loss: {loss.item()}")
            
#%%

model.eval()

#%%
"""
correct = []
incorrect = []
for (features, label) in test_loader:
    prediction = round(int(model(features)))
    _ = features.tolist()[0]
    _ = [str(int(x)) for x in _]
    _ = "".join(_)
    _ = int(_, 2)
    if prediction == int(label):
        correct += [_]
    else:
        incorrect += [_]
"""
#%%
"""
plt.hist(correct, bins=10, edgecolor='black') # 'bins' controls the number of intervals
plt.hist(incorrect, bins=10, edgecolor='black') 
"""
#%%

n_correct = 0
for i, (features, label) in enumerate(test_loader):
    prediction = round(int(model(features)))
    if i < 15:
        _ = features.tolist()[0]
        _ = [str(int(x)) for x in _]
        binary = "".join(_)
        number = int(binary, 2)
        print(f"{number} = {binary}")
        print(f"Prediction: {prediction}")
        print(f"Actual:     {int(label)}")
        print("--------------------------")
    if prediction == int(label):
        n_correct += 1
    
print(f"Proportion Correct: {n_correct} / {len(test_loader)} = {n_correct / len(test_loader)}")
print(f"Guessing 0 on Everything:       {(divisibility - 1) / divisibility}")
    


#%%

"""
It can do multiples of 2 perfectly, it seems.
All others seem to be around "guessing 0 on everything". 
Probably need to inflate how many targets there are.
Or intelligently design the NN.
"""




































































