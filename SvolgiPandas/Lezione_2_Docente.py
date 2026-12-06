import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

#Crea un dataset semplice a partire da un dict

#Creo una serie con dati e indici
ds0  = pd.DataFrame({'col1':[1000, 1200, 900], 'col2':[8,7,6]}, index=['A', 'B', 'C'])


ds = pd.DataFrame({'Citta':['Parigi', 'Londra'], 'Popolazione':[50000, 35000]}, index=['P', 'L'])
print("**************************************************************")
print("Stampa il dizionario ")
print("**************************************************************")
print(ds)


#Carica un dataset da csv
titanic_ds = pd.read_csv('Titanic.csv')
print(titanic_ds)

#Carica un dataset da csv
pokemon_ds = pd.read_csv('pokemon.csv')
print(pokemon_ds)


print("**************************************************************")
print("Stampa la dimensione righe colonne")
print("**************************************************************")
print(titanic_ds.shape)

print("**************************************************************")
print("Stampa le prime cinque")
print("**************************************************************")
print(titanic_ds.head())

print("**************************************************************")
print("Stampa le ultime cinque")
print("**************************************************************")
print(titanic_ds.tail())

print("**************************************************************")
print("Sei righe casuali")
print("**************************************************************")
print(titanic_ds.sample(6))

print("**************************************************************")
print("1% casuali")
print("**************************************************************")
print(titanic_ds.sample(frac=0.01))


print("**************************************************************")
print("Conteggio Statistiche su tutte le colonne")
print("**************************************************************")
print(titanic_ds.describe())
print(titanic_ds.describe(include='all'))

print("**************************************************************")
print("Info su occupazione di memoria e tipo di colonne")
print("**************************************************************")
print(titanic_ds.info())

print("**************************************************************")
print("Include colonne di un certo tipo")
print("**************************************************************")
print(titanic_ds.select_dtypes(include=[object]))

print("**************************************************************")
print("Esclude colonne di un certo tipo")
print("**************************************************************")
print(titanic_ds.select_dtypes(exclude=[object]))

print("**************************************************************")
print("Proiezione colonna Age")
print("**************************************************************")
print(titanic_ds['Age'])

print("**************************************************************")
print("Proiezione colonna Age, filtra righe: molto meglio di quella dopo")
print("**************************************************************")
print(titanic_ds['Age'][1])

print("**************************************************************")
print("Proiezione colonna Age, filtra righe: se intervallo capisce che sono righe")
print("**************************************************************")
print(titanic_ds[1:4]['Age'])


print("**************************************************************")
print("Stampa i nomi delle colonne")
print("**************************************************************")
print(pokemon_ds.columns)


print("**************************************************************")
print("Indici")
print("**************************************************************")
print(pokemon_ds.index)


print("**************************************************************")
print("label Indici")
print("**************************************************************")
print(ds0.index)

print("**************************************************************")
print("proietta filtra")
print("**************************************************************")
print(pokemon_ds[['#', 'Name']][1:4])

print("**************************************************************")
print("proietta filtra")
print("**************************************************************")
print(ds0[['col1', 'col2']]['A':'B'])


print("**************************************************************")
print("Filra")
print("**************************************************************")
print(pokemon_ds.filter(items=['Name', 'Defense']))

print("**************************************************************")
print("Query")
print("**************************************************************")
print(pokemon_ds.query('Total > 200 and Speed < 80')[['Name', 'Type 1']][1:10])

sns.pairplot(titanic_ds, hue='target_class')
plt.show()
