import pandas as pd

df = pd.read_csv("marketing_AB.csv", index_col=0)
print(df.shape)
print(df.head())
print(df['test group'].value_counts())
print(df['converted'].value_counts())
print(df.groupby('test group')['converted'].mean())