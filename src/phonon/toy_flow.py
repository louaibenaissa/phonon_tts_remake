import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F


import matplotlib.pyplot as plt 

def sample_x1(batch_size):
    coins = np.random.binomial(1, 0.5, (batch_size,))
    batch = coins* np.random.normal(3, 0.35, batch_size) + (1-coins)* np.random.normal(-3, 0.35, batch_size)
    return torch.from_numpy(batch).float().unsqueeze(-1)

def sample_x0(batch_size):
    batch = np.random.normal(size=(batch_size))
    return torch.from_numpy(batch).float().unsqueeze(-1)

class VelocityNetwork(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.vel = nn.Sequential(nn.Linear(2, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))
    def forward(self, xt, t):
        return self.vel(torch.cat([t, xt], dim=-1))

model = VelocityNetwork(64)
mse = nn.MSELoss()
optim = torch.optim.Adam(model.parameters(), lr = 1e-3)

Nsteps = 5_000

B = 64
for step in range(Nsteps):
    t = torch.rand(B, 1)
    x0 = sample_x0(B)
    x1 = sample_x1(B)
    xt = x0 + t*(x1-x0)

    vel_pred = model(xt, t)
    loss = mse(vel_pred,x1-x0)
    loss.backward()
    optim.step()
    optim.zero_grad()
    if not step%500:
        print(f"step : {step}, loss: {loss.item()}")
def sampler(n, N, model=model):
    with torch.no_grad():
        x = sample_x0(n)
        deltat = 1/N
        for k in range(N):
            t = k / N * torch.ones(n,1).float()
            vel = model(x, t)
            x = x + deltat * vel

        plt.hist(x.squeeze().numpy(), bins=100)
        plt.show()

sampler(10_000, 50)
sampler(10_000, 1)

class AverageVelocityNetwork(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.vel = nn.Sequential(nn.Linear(3, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))
    def forward(self, xt, t, s):
        return self.vel(torch.cat([t, s, xt], dim=-1))


model = AverageVelocityNetwork(64)
mse = nn.MSELoss()
optim = torch.optim.Adam(model.parameters(), lr = 1e-3)

Nsteps = 5_000

B = 1000
for step in range(Nsteps):
    a, b = torch.rand(B,1), torch.rand(B,1)
    s = torch.minimum(a,b)
    t = torch.maximum(a,b)
    x0 = sample_x0(B)
    x1 = sample_x1(B)
    
    xs = x0 + s*(x1-x0)
    xt = x0 + t*(x1-x0)
    uxt_pred = model(xt, t, t)

    def landing(t):
        return xs + (t-s)*model(xs, t, s)
    Xt, dXt = torch.func.jvp(landing, (t,), (torch.ones_like(t),))
    with torch.no_grad():
        dXt_pred = model(Xt, t, t)
    loss_1 = mse(uxt_pred, (x1-x0))
    loss_2 = mse(dXt,dXt_pred)
    loss = loss_1 +  loss_2 
    loss.backward()
    optim.step()
    optim.zero_grad()
    if not step%500:
        print(f"step : {step} |  loss 1: {loss_1.item()} | loss 2 : {loss_2}")


def sampler(n, N, model=model):
    with torch.no_grad():
        x = sample_x0(n)
        deltat = 1/N
        for k in range(N):
            s = k / N * torch.ones(n,1).float()
            t = (k+1) / N * torch.ones(n,1).float()
            vel = model(x, t, s)
            x = x + deltat * vel

        plt.hist(x.squeeze().numpy(), bins=100)
        plt.show()

sampler(10_000, 50)
sampler(10_000, 1)