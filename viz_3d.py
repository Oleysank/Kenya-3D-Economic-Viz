import pandas as pd 
import numpy as np 
import matplotlib.pyplot as plt 
from sklearn.linear_model import LinearRegression 
df = pd.read_csv("macro_data.csv") 
X = df[['CBR', 'Inflation']].values 
y = df['USD_KES'].values 
model = LinearRegression().fit(X, y) 
fig = plt.figure(figsize=(10, 8)) 
ax = fig.add_subplot(111, projection='3d') 
ax.scatter(df['CBR'], df['Inflation'], df['USD_KES'], color='blue', alpha=0.5, label='Actual Data') 
x_range = np.linspace(df['CBR'].min(), df['CBR'].max(), 10) 
y_range = np.linspace(df['Inflation'].min(), df['Inflation'].max(), 10) 
x_mesh, y_mesh = np.meshgrid(x_range, y_range) 
z_mesh = model.intercept_ + model.coef_[0]*x_mesh + model.coef_[1]*y_mesh 
ax.plot_surface(x_mesh, y_mesh, z_mesh, color='red', alpha=0.3) 
ax.set_xlabel('CBR (%)') 
ax.set_ylabel('Inflation (%)') 
ax.set_zlabel('USD/KES') 
plt.title('3D Economic Model: CBR vs Inflation vs USD/KES') 
plt.savefig('economic_3d_viz.png') 
print("3D Plot saved as economic_3d_viz.png") 
plt.show() 
