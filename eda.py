import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
data = pd.read_csv("dataset/creditcard.csv")

# Graph 1: Normal vs Fraud transactions
plt.figure(figsize=(7, 5))

sns.countplot(x="Class", data=data)

plt.title("Normal vs Fraud Transactions")
plt.xlabel("Transaction Type (0 = Normal, 1 = Fraud)")
plt.ylabel("Number of Transactions")

plt.show()


# Graph 2: Transaction amount distribution
plt.figure(figsize=(7, 5))

sns.histplot(data["Amount"], bins=50)

plt.title("Transaction Amount Distribution")
plt.xlabel("Transaction Amount")
plt.ylabel("Frequency")

plt.show()


# Graph 3: Fraud vs Normal transaction amounts
plt.figure(figsize=(7, 5))

sns.boxplot(x="Class", y="Amount", data=data)

plt.title("Transaction Amount by Class")
plt.xlabel("0 = Normal, 1 = Fraud")
plt.ylabel("Transaction Amount")

plt.show()