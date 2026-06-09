
import pandas as pd

data1=pd.read_csv('../data/output1.csv')
print(data1.shape , "class 0")
_data_ = data1.dropna()
print(_data_.shape , "class 0 after dropna")

data2=pd.read_csv('../data/output2.csv')
print(data2.shape , "class 1")
_data_ = data2.dropna()
print(_data_.shape , "class 1 after dropna")

data3=pd.read_csv('../data/output3.csv')
print(data3.shape , "class 2")
_data_ = data3.dropna()
print(_data_.shape , "class 2 after dropna")

data=pd.concat([data1,data2,data3])
print(data.shape , "classes 0, 1, 2 after concat")

from sklearn.utils import shuffle
data=shuffle(data)

data.head()

data = data.dropna()
print(data.shape , "classes 0, 1, 2 after concat and dropna")

print(data.head())

data.to_csv('../data/data.csv',index=False)