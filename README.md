# Data-cleaning-and-preprocessing-Tool
# Titanic Data Cleaning Project
# Author: Abhishek Kumar Rajak
# Description: Clean and preprocess Titanic dataset for machine learning

# 📦 Step 1: Import Libraries
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler

# 📥 Step 2: Load Dataset
df = pd.read_csv("https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv")
print("Initial Data Snapshot:")
print(df.head())

# 🔍 Step 3: Explore Missing Data
print("\nMissing Values Summary:")
print(df.isnull().sum())
sns.heatmap(df.isnull(), cbar=False, cmap='viridis')
plt.title("Missing Data Heatmap")
plt.show()

# 🧹 Step 4: Handle Missing Values
df['Age'].fillna(df['Age'].median(), inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)
df.drop('Cabin', axis=1, inplace=True)

# 🔄 Step 5: Encode Categorical Variables
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
df = pd.get_dummies(df, columns=['Embarked'], drop_first=True)

# 🧼 Step 6: Drop Irrelevant Columns
df.drop(['Name', 'Ticket', 'PassengerId'], axis=1, inplace=True)

# 📊 Step 7: Normalize Numerical Features
scaler = MinMaxScaler()
df[['Age', 'Fare']] = scaler.fit_transform(df[['Age', 'Fare']])

# ✅ Step 8: Final Cleaned Dataset
print("\nCleaned Data Snapshot:")
print(df.head())

# 💾 Step 9: Save Cleaned Data
df.to_csv("cleaned_titanic.csv", index=False)
print("\nCleaned dataset saved as 'cleaned_titanic.csv'")
