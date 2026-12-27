import pandas as pd

# Load the dataset
data = pd.read_csv("dataset/creditcard.csv")

# Display first 5 transactions
print("First 5 transactions:")
print(data.head())

# Display dataset size
print("\nDataset shape:")
print(data.shape)

# Check missing values
print("\nMissing values:")
print(data.isnull().sum().sum())

# Count normal and fraud transactions
print("\nTransaction types:")
print(data["Class"].value_counts())
# Count normal and fraudulent transactions
normal = (data["Class"] == 0).sum()
fraud = (data["Class"] == 1).sum()

print("\nNormal transactions:", normal)
print("Fraudulent transactions:", fraud)

print("\nFraud percentage:")
print((fraud / len(data)) * 100)