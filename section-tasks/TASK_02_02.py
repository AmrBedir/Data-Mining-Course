import pandas as pd
import os
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')

# Import file with whitespace delimiter and skip header/footer rows
# 'na_values' identifies '?' and '.' as missing data
df_logs = pd.read_table(os.path.join(DATA_DIR, 'hardware_logs.txt'), 
                        skiprows=4, 
                        skipfooter=1, 
                        sep=r'\s+', 
                        na_values=['?', '.'], 
                        engine='python')

# Replace all NaN values with "N/A"
df_logs = df_logs.fillna("N/A")

# Display the cleaned DataFrame
print(df_logs)