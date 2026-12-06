import pandas as pd
import matplotlib.pyplot as plt

#Creo una serie con dati (gli indici vengono assegnati automaticamente')
s1  = pd.Series([1000, 1200, 900]])

#Creo una serie con dati e indici
s  = pd.Series([1000, 1200, 900], index=['A', 'B', 'C'])

fig, axes = plt.subplots(1, 4, figsize=(4, 3))

axes[0].plot(s.index, s.values)

s.plot(ax=axes[0], kind='bar')


print(ds.loc['P'])

from sklearn import datasets
iris = datasets.load_iris() 