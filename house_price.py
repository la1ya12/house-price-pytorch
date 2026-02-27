# House Price Prediction using PyTorch
# California Housing Dataset

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error


# 1. Load Dataset


data = fetch_california_housing()
X = data.data
y = data.target.reshape(-1, 1)


# 2. Preprocess Data


scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)



# 3. Convert to PyTorch Tensors

X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.float32)
 
# 4. Build Model


class HousePriceModel(nn.Module):
    def __init__(self):
        super(HousePriceModel, self).__init__()
        
        self.layer1 = nn.Linear(8, 64)
        self.layer2 = nn.Linear(64, 32)
        self.output = nn.Linear(32, 1)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.layer1(x))
        x = self.relu(self.layer2(x))
        x = self.output(x)
        return x


model = HousePriceModel()



# 5. Define Loss & Optimizer


criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)


# 6. Train Model


epochs = 100
losses = []

for epoch in range(epochs):
    
    model.train()
    
    outputs = model(X_train)
    loss = criterion(outputs, y_train)
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    losses.append(loss.item())
    
    if (epoch + 1) % 10 == 0:
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}")


# 7. Evaluate Model


model.eval()

with torch.no_grad():
    predictions = model(X_test)
    mse = mean_squared_error(y_test.numpy(), predictions.numpy())
    
print("\nFinal Test MSE:", mse)

# 8. Compare Predictions

print("\nSample Predictions vs Actual Values:")
for i in range(5):
    print(f"Predicted: {predictions[i].item():.3f} | Actual: {y_test[i].item():.3f}")

# 9. Plot Loss Curve


plt.plot(losses)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training Loss Over Epochs")
plt.show()