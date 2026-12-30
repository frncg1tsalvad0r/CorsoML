In Python (e in particolare in NumPy e Pandas), tutti e quattro rappresentano valori mancanti o nulli, ma appartengono a librerie diverse, hanno tipi di dato diversi e si comportano in modo diverso nei calcoli e nei confronti.

| Valore | Libreria | Tipo di dato (`type`) | Uso principale e comportamento chiave |
| --- | --- | --- | --- |
| **`None`** | Python nativo | `NoneType` | Assenza generica di un valore in Python. In Pandas, se inserito in una colonna numerica, viene spesso convertito automaticamente in `np.nan` (trasformando gli interi in `float`). |
| **`np.nan`** | NumPy | `float` | *Not a Number*. Lo standard storico di NumPy/Pandas per i dati mancanti numerici. Essendo tecnicamente un `float`, forza le colonne di interi a diventare `float64`. **Attenzione:** `np.nan == np.nan` restituisce `False`. |
| **`pd.NA`** | Pandas | `NAType` | Introdotto da Pandas (v1.0+) come valore mancante **universale** e *type-agnostic*. Permette di avere valori nulli in colonne di interi (`Int64`), booleani (`boolean`) e stringhe (`string`) senza convertirle in `float`. Propaga il valore mancante nelle operazioni logiche e matematiche (`pd.NA == pd.NA` restituisce `pd.NA`). |
| **`pd.NaT`** | Pandas | `NaTType` | *Not a Time*. L'equivalente di `np.nan` dedicato esclusivamente a date, orari e intervalli temporali (`datetime64`, `timedelta64`). |

---

### Dettagli pratici e differenze nel comportamento

* **Confronti e uguaglianza:**
* `None is None` → `True` (`None == None` → `True`)
* `np.nan == np.nan` → `False` (per lo standard IEEE 754 dei numeri in virgola mobile)
* `pd.NaT == pd.NaT` → `False`
* `pd.NA == pd.NA` → `pd.NA` (valore booleano incerto/tri-stato: `True`, `False` o `pd.NA`)
* *Nota:* In Pandas, funzioni come `pd.isna()` o `.isnull()` riconoscono correttamente **tutti e quattro** come valori mancanti.


* **Impatto sui tipi di colonna (Dtype) in Pandas:**
* Con `np.nan`, una serie `[1, 2, np.nan]` diventa automaticamente `float64` (`[1.0, 2.0, nan]`), perché gli interi standard di NumPy (`int64`) non supportano valori nulli.
* Con `pd.NA` e i tipi *nullable* di Pandas (es. `dtype="Int64"` con la `I` maiuscola), `[1, 2, pd.NA]` resta un intero (`[1, 2, <NA>]`).


* **Operazioni matematiche:**
* `1 + None` → solleva un `TypeError` in Python puro.
* `1 + np.nan` → restituisce `nan`.
* `1 + pd.NA` → restituisce `pd.NA`.
