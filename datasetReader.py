
import pandas as pd
import numpy as np

data=pd.read_csv("data/Automobile_data.csv")
data = data.replace('?', np.nan)
data=data.drop(columns="")
print(data.shape)