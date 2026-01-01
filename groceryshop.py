import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


data = pd.read_csv("Groceries data.csv")
print(data.head())
print(data.info())

print("Total Transactions:", data['Member_number'].nunique())
print("Total Items:", data['itemDescription'].nunique())
print("Total Records:", len(data))


data = pd.read_csv("Groceries data.csv")
print(data.head())
print(data.info())

print("Total Transactions:", data['Member_number'].nunique())
print("Total Items:", data['itemDescription'].nunique())
print("Total Records:", len(data))


top_items = data['itemDescription'].value_counts().head(10)

plt.figure(figsize=(8,5))
sns.barplot(x=top_items.values, y=top_items.index)
plt.title("Top 10 Most Frequently Sold Items")
plt.xlabel("Count")
plt.ylabel("Item")
plt.show()


transaction_size = data.groupby('Member_number').size()

plt.figure(figsize=(6,4))
sns.boxplot(transaction_size)
plt.title("Items per Transaction")
plt.show()


transactions = data.groupby('Member_number')['itemDescription'].apply(list)
transactions_list = transactions.tolist()


te = TransactionEncoder()
te_array = te.fit(transactions_list).transform(transactions_list)

basket = pd.DataFrame(te_array, columns=te.columns_)
print(basket.head())


frequent_itemsets = apriori(
    basket,
    min_support=0.02,
    use_colnames=True
)

print(frequent_itemsets.sort_values('support', ascending=False).head(10))


rules = association_rules(
    frequent_itemsets,
    metric="lift",
    min_threshold=1
)

rules = rules.sort_values(by="lift", ascending=False)
print(rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']].head(10))


plt.figure(figsize=(10,8))
sns.heatmap(basket.corr().iloc[:20, :20], cmap='coolwarm')
plt.title("Item Co-occurrence Heatmap")
plt.show()


customer_data = data.groupby('Member_number').agg({
    'itemDescription': 'count'
}).rename(columns={'itemDescription': 'Total_Items'})

customer_data['Transactions'] = data.groupby('Member_number').size()
customer_data['Avg_Items'] = customer_data['Total_Items'] / customer_data['Transactions']

print(customer_data.head())


scaler = StandardScaler()
scaled_data = scaler.fit_transform(customer_data)


kmeans = KMeans(n_clusters=3, random_state=42)
customer_data['Cluster'] = kmeans.fit_predict(scaled_data)


plt.figure(figsize=(7,5))
sns.scatterplot(
    x=customer_data['Total_Items'],
    y=customer_data['Avg_Items'],
    hue=customer_data['Cluster'],
    palette='Set2'
)
plt.title("Customer Segmentation")
plt.xlabel("Total Items Purchased")
plt.ylabel("Average Items per Visit")
plt.show()


print(customer_data.groupby('Cluster').mean())


print("Most Frequently Sold Items:")
print(top_items)

print("\nImportant Items to Always Keep in Stock:")
essential_items = top_items.index.tolist()
print(essential_items)
