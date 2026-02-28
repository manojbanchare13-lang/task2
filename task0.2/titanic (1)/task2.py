import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load dataset (use script directory so relative paths work)
BASE_DIR = os.path.dirname(__file__)
df = pd.read_csv(os.path.join(BASE_DIR, "train.csv"))

# Show first rows
print("First 5 rows:\n", df.head())

# Check missing values
print("\nMissing values:\n", df.isnull().sum())

# Fill missing values (avoid chained-assignment warnings)
df['Age'] = df['Age'].fillna(df['Age'].mean())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

# Drop Cabin (too many nulls)
df.drop('Cabin', axis=1, inplace=True)

# Info
print("\nDataset Info:")
print(df.info())

# =====================
# EDA VISUALIZATIONS
# =====================

# Survival count
sns.countplot(x='Survived', data=df)
plt.title("Survival Count")
plt.show()

# Gender vs Survival
sns.countplot(x='Sex', hue='Survived', data=df)
plt.title("Gender vs Survival")
plt.show()

# Age distribution
sns.histplot(df['Age'], bins=20)
plt.title("Age Distribution")
plt.show()

# Class vs Survival
sns.countplot(x='Pclass', hue='Survived', data=df)
plt.title("Pclass vs Survival")
plt.show()