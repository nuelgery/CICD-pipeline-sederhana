import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# LOAD DATASET
df = pd.read_csv("Walmart.csv")

# CONVERT DATE & FEATURE ENGINEERING
df['Date'] = pd.to_datetime(df['Date'], format='%d-%m-%Y')
df['Year'] = df['Date'].dt.year
df['Month'] = df['Date'].dt.month
df['Week'] = df['Date'].dt.isocalendar().week
df = df.drop('Date', axis=1)

# ONE HOT ENCODING
df = pd.get_dummies(df, columns=['Store'], drop_first=True)

# MENENTUKAN X DAN y
X = df.drop('Weekly_Sales', axis=1)
y = df['Weekly_Sales']

# TRAIN TEST SPLIT & SCALING
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# MEMBUAT MODEL & PREDIKSI
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# EVALUASI MODEL
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

# SIMPAN METRIK KE TEXT FILE (Penting untuk CI/CD)
with open("metrics.txt", "w") as f:
    f.write(f"MAE : {mae}\n")
    f.write(f"MSE : {mse}\n")
    f.write(f"R2 Score : {r2}\n")

# VISUALISASI (Simpan sebagai Gambar)
plt.figure(figsize=(10,6))
sns.heatmap(df.corr(numeric_only=True), cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.savefig("correlation_heatmap.png")
plt.close()

plt.figure(figsize=(8,6))
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted")
plt.savefig("actual_vs_predicted.png")
plt.close()

print("Proses training selesai dan hasil telah disimpan.")