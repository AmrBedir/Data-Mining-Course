import pandas as pd

# Create the inventory DataFrame
inventory = pd.DataFrame({
    'Product': ['Laptop', 'Mouse', 'Monitor', 'Keyboard', 'Webcam', 'Mic'],
    'Stock': [15, 120, 8, 45, 30, 12],
    'Price': [1200, 25, 300, 75, 90, 150]
})

# 1. Get the total number of product types
total_products = len(inventory)

# 2. Extract a random sample of 3 products
sample_3 = inventory.sample(n=3)

# 3. Sort the inventory by Stock in descending order 
sorted_inventory = inventory.sort_values('Stock', ascending=False) 

# 4. Filter the data for Price >= 100
expensive_products = inventory.query('Price >= 100') 

# 5. Display the first 2 rows of the inventory
top_2_rows = inventory.head(2) 

# Displaying results for demonstration
print(f"Total Products: {total_products}")
print(top_2_rows)