import pandas as pd
import os
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')

# Load only the first 7 rows and specific columns
df = pd.read_csv(os.path.join(DATA_DIR, 'sales_data.csv'), nrows=7, usecols=['Transaction_ID', 'Product_Name'])

# Iterate and print using f-strings
for index, row in df.iterrows():
    print(f"Processing ID #{row['Transaction_ID']}: Item name is {row['Product_Name']}.")