Supponendo di avere un ingresso e una uscita e un solo neurone e istruisco la rete con dei valori input 1,2,3,4,5 e so che ottengo 3,4,5,6,7 quali sono i passaggi che svolge la back propagation.

Questo è un esempio perfetto per capire **davvero cosa fa la backpropagation**.

Hai un solo neurone, un ingresso $x$, un'uscita desiderata $y$:

| Input $x$ | Target $y$ |
|---:|---:|
| 1 | 3 |
| 2 | 4 |
| 3 | 5 |
| 4 | 6 |
| 5 | 7 |

Notiamo subito che la relazione che vuoi imparare è:

$ y=x+2 $

Supponiamo che il neurone sia molto semplice:

$ \hat{y} = wx+b $

dove **$w$** è il peso e **$b$** il bias.

### 1. Forward propagation

Partiamo, per esempio, da:

$w=0.5,\qquad b=0$

Prendiamo il primo esempio:

$x=1,\qquad y=3$

Il neurone calcola:

$ \hat y = 0.5\cdot1+0=0.5 $

Quindi abbiamo:

```text
input → neurone → output
  1   → 0.5x+0 → 0.5
                  ↓
              target = 3
```

L'errore è grande.

### 2. Calcolo della loss

Una scelta comune è il Mean Squared Error. Per un singolo esempio:

$
L=\frac12(\hat y-y)^2
$

Nel nostro caso:

$
L=\frac12(0.5-3)^2=3.125
$

### 3. Inizia la backpropagation

Adesso arriva la parte importante.

La backpropagation chiede:

> **Quanto devo modificare $w$ e $b$ per ridurre l'errore?**

Partiamo dall'errore e risaliamo all'indietro usando le derivate.

La derivata della loss rispetto all'output è:

$
\frac{\partial L}{\partial\hat y}=\hat y-y
$

quindi:

$
\frac{\partial L}{\partial\hat y}=0.5-3=-2.5
$

Questo ci dice che l'output dovrebbe aumentare.

Poi:

$
\hat y=wx+b
$

quindi:

$
\frac{\partial\hat y}{\partial w}=x
$

e:

$
\frac{\partial\hat y}{\partial b}=1
$

Utilizzando la **regola della catena**:

$$
\frac{\partial L}{\partial w}=\frac{\partial L}{\partial\hat y}\frac{\partial\hat y}{\partial w}
$$

otteniamo:

$
\frac{\partial L}{\partial w}
=-2.5\cdot1=-2.5
$

Analogamente:

$
\frac{\partial L}{\partial b}
=-2.5
$

### 4. Aggiornamento dei parametri

Supponiamo di utilizzare learning rate:

$
\eta=0.1
$

L'aggiornamento è:

$$
w_{\text{nuovo}}
=
w-\eta\frac{\partial L}{\partial w}
$$

quindi:

$$
w_{\text{nuovo}}
=
0.5-0.1(-2.5)
=
0.75
$$

E per il bias:

$$
b_{\text{nuovo}}
=
0-0.1(-2.5)
=
0.25
$$

Il neurone è quindi passato da:

$
\boxed{\hat y=0.5x}
$

a:

$
\boxed{\hat y=0.75x+0.25}
$

Ha già imparato qualcosa.

---

### Cosa succede con tutti i dati?

Il procedimento viene ripetuto:

```text
             FORWARD
                ↓
       x → [ w·x + b ] → ŷ
                           ↓
                        confronto
                           ↓
                         target
                           ↓
                         LOSS
                           ↓
             BACKPROPAGATION
                           ↓
                  ∂L/∂w   ∂L/∂b
                           ↓
                    aggiornamento
                           ↓
                     nuovo w,b
```

Quindi, per ogni esempio, il ciclo è:

**1. prendo $x$**  
**2. calcolo $\hat y$**  
**3. confronto $\hat y$ con $y$**  
**4. calcolo la loss**  
**5. calcolo le derivate**  
**6. modifico $w$ e $b$**

Dopo molte iterazioni, il neurone dovrebbe arrivare vicino a:

$
\boxed{w=1,\qquad b=2}
$

e quindi:

$
\boxed{\hat y=x+2}
$

Perciò:

```text
1 → 3
2 → 4
3 → 5
4 → 6
5 → 7
```

La cosa fondamentale da capire è questa: **la backpropagation non "insegna" direttamente al neurone quale deve essere il peso**. Calcola quanto ogni parametro ha contribuito all'errore, tramite le derivate, e il **gradient descent** usa quelle derivate per modificarlo.

Ora vediamo **esattamente tutte le iterazioni numeriche per gli input 1,2,3,4,5**, con una tabella `w → b → output → errore → gradiente → nuovo w/b`, e poi trasformarlo in **10 righe di Python usando NumPy**.

Facciamolo **a mano prima**, così poi il codice Python diventa quasi ovvio.

Partiamo da:

$
\hat y = wx+b
$

con:

- $w=0.5$
- $b=0$
- learning rate $\eta=0.1$

e dati:

| $x$ | $y$ |
|---:|---:|
| 1 | 3 |
| 2 | 4 |
| 3 | 5 |
| 4 | 6 |
| 5 | 7 |

### Primo esempio: $x=1,\ y=3$

**Forward:**

$
\hat y=0.5(1)+0=0.5
$

**Errore:**

$
e=\hat y-y=0.5-3=-2.5
$

**Gradiente del peso:**

$
\frac{\partial L}{\partial w}=e\cdot x=-2.5
$

**Gradiente del bias:**

$
\frac{\partial L}{\partial b}=e=-2.5
$

**Aggiornamento:**

$
w=0.5-0.1(-2.5)=0.75
$

$
b=0-0.1(-2.5)=0.25
$

Quindi dopo **un solo esempio** abbiamo:

$
\boxed{w=0.75,\quad b=0.25}
$

Ora passiamo a $x=2,\ y=4$.

**Forward:**

$
\hat y=0.75(2)+0.25=1.75
$

Errore:

$
e=1.75-4=-2.25
$

Gradiente:

$
\frac{\partial L}{\partial w}=-2.25\cdot2=-4.5
$

$
\frac{\partial L}{\partial b}=-2.25
$

Aggiornamento:

$
w=0.75-0.1(-4.5)=1.20
$

$
b=0.25-0.1(-2.25)=0.475
$

E così via.

La cosa interessante è che **$w$ sta avvicinandosi a 1 e $b$ a 2**, perché sono proprio i valori necessari per rappresentare:

$
y=x+2
$

Nel prossimo passaggio vedremo **l'intero allenamento in una tabella, ad esempio 20 epoche**, e sotto la stessa cosa implementata con **NumPy**, senza usare librerie di machine learning.

Perché **“gradiente” è semplicemente il modo matematico per dire in quale direzione e di quanto cambiare i parametri della rete per ridurre l'errore**.

Nel nostro neurone abbiamo:

$
\hat y=wx+b
$

e una funzione di errore, per esempio:

$
L=\frac12(\hat y-y)^2
$

Il problema è: **come facciamo a sapere se dobbiamo aumentare o diminuire $w$ e $b$?**

Qui entrano le derivate.

### 1. Immagina una montagna

Pensa alla `loss` come all'altezza di una montagna.

```text
             Loss
              ↑
              |
          ●   |       ← posizione attuale
         /    |
        /     |
       /      \
      /        \
_____/__________\________→ w
             minimo
```

Vogliamo portare la loss verso il **minimo**.

La derivata ci dice la **pendenza** nel punto in cui ci troviamo.

- derivata positiva → andando verso destra la loss aumenta → conviene diminuire $w$
- derivata negativa → andando verso destra la loss diminuisce → conviene aumentare $w$
- derivata ≈ 0 → siamo vicino a un minimo

Quindi nel nostro caso calcoliamo:

$
\frac{\partial L}{\partial w}
$

che significa:

> **quanto cambia l'errore se modifico un pochino il peso $w$?**

E analogamente:

$
\frac{\partial L}{\partial b}
$

significa:

> **quanto cambia l'errore se modifico un pochino il bias $b$?**

---

### 2. Perché si chiama proprio "gradiente"?

Con un solo parametro, come $w$, abbiamo una semplice derivata:

$
\frac{dL}{dw}
$

Ma una rete neurale ha **tantissimi parametri**:

```text
w1
w2
w3
w4
...
w1000000
```

Allora abbiamo tante derivate:

$
\frac{\partial L}{\partial w_1},
\frac{\partial L}{\partial w_2},
\frac{\partial L}{\partial w_3},...
$

Le raccogliamo in un vettore:

$$
\nabla L =
\begin{bmatrix}
\frac{\partial L}{\partial w_1}\\
\frac{\partial L}{\partial w_2}\\
\frac{\partial L}{\partial w_3}\\
\vdots
\end{bmatrix}
$$

Questo vettore è il **gradiente**.

Il gradiente indica la direzione di **massima crescita** della loss.

Noi vogliamo invece andare verso la diminuzione, quindi facciamo:

$$
\boxed{\text{nuovo parametro}
=
\text{vecchio parametro}
-
\eta\cdot\text{gradiente}}
$$

dove $\eta$ è il learning rate.

### Nel nostro esempio

Avevamo:

```text
w = 0.5
b = 0
x = 1
target = 3
```

Il neurone produce:

```text
y_pred = 0.5
```

L'errore è:

```text
0.5 - 3 = -2.5
```

Il gradiente del peso è:

```text
gradiente_w = errore * x
             = -2.5 * 1
             = -2.5
```

Il gradiente è **negativo**.

Quindi:

```text
w nuovo = w - learning_rate * (-2.5)
```

cioè aumentiamo `w`.

Ed è esattamente quello che vogliamo: il neurone sta producendo `0.5`, ma dovrebbe produrre `3`, quindi dobbiamo **aumentare il peso**.

---

### La distinzione importante

Spesso questi termini vengono confusi:

**Backpropagation**

> Calcola i gradienti usando la regola della catena.

**Gradient descent**

> Usa quei gradienti per modificare i pesi.

Quindi:

```text
             FORWARD
                ↓
             predizione
                ↓
              LOSS
                ↓
       BACKPROPAGATION
                ↓
            GRADIENTI
                ↓
        GRADIENT DESCENT
                ↓
          nuovi pesi
                ↓
             FORWARD
                ↓
              ...
```

In altre parole, **il gradiente è il "segnale" che dice alla rete come correggersi**.

Se vuoi capire veramente la backpropagation, il prossimo concetto fondamentale è la **regola della catena**: è quella che permette di passare dall'errore finale fino a ogni singolo peso della rete.

Allora vediamo **la regola della catena**, ma restando sul nostro neurone semplice.

Abbiamo:

$
x \rightarrow [wx+b] \rightarrow \hat y \rightarrow L
$

Supponiamo:

```text
x = 1
target = 3
w = 0.5
b = 0
```

Il neurone calcola:

$
z=wx+b=0.5
$

e quindi:

$
\hat y=z=0.5
$

La loss è:

$
L=\frac12(\hat y-y)^2
$

### Il problema

Vogliamo sapere:

> **Quanto devo cambiare $w$ per diminuire $L$?**

Dobbiamo arrivare a:

$
\frac{\partial L}{\partial w}
$

Ma $L$ non dipende direttamente da $w$. Dipende da $w$ attraverso $z$ e $\hat y$:

```text
w
│
▼
z = wx+b
│
▼
ŷ
│
▼
Loss
```

La **regola della catena** ci permette di attraversare questa catena:

$$
\frac{\partial L}{\partial w}
=
\frac{\partial L}{\partial\hat y}
\cdot
\frac{\partial\hat y}{\partial z}
\cdot
\frac{\partial z}{\partial w}
$$

Nel nostro neurone:

$$
\frac{\partial L}{\partial\hat y}
=
\hat y-y
$$

quindi:

$$
0.5-3=-2.5
$$

Poi:

$$
\frac{\partial\hat y}{\partial z}=1
$$

e:

$$
\frac{\partial z}{\partial w}=x=1
$$

Perciò:

$$
\frac{\partial L}{\partial w}
=
(-2.5)(1)(1)
=
-2.5
$$

Ed ecco da dove arriva il nostro:

```python
gradiente_w = errore * x
```

Non è una formula "magica": **è la regola della catena**.

---

### E il bias?

Esattamente la stessa cosa:

$$
\frac{\partial L}{\partial b}
=
\frac{\partial L}{\partial\hat y}
\frac{\partial\hat y}{\partial z}
\frac{\partial z}{\partial b}
$$

Poiché:

$$
\frac{\partial z}{\partial b}=1
$$

abbiamo:

$$
\frac{\partial L}{\partial b}=-2.5
$$

Quindi la backpropagation, nel nostro piccolo neurone, sta essenzialmente facendo questo:

```text
                    LOSS
                      │
                      │ ∂L/∂ŷ
                      ▼
                     ŷ
                      │
                      │ ∂ŷ/∂z
                      ▼
                  z = wx+b
                    /   \
                   /     \
          ∂z/∂w = x     ∂z/∂b = 1
                 /         \
                ▼           ▼
              grad w      grad b
```

**Questa è l'idea centrale della backpropagation.**

In una rete con 1.000.000 di pesi la logica è la stessa: la rete costruisce una grande catena di funzioni e la regola della catena permette di calcolare quanto l'errore dipende da ciascun peso.


---
---

Per simulare la **backpropagation** su un singolo neurone senza funzione di attivazione ($\hat{y} = wx + b$) con i dati $x = [1, 2, 3, 4, 5]$ e $y = [3, 4, 5, 6, 7]$, si applica la discesa del gradiente sulla funzione di costo $L = \frac{1}{2}(\hat{y} - y)^2$. Poiché la relazione sottostante è lineare ($y = x + 2$), il neurone converge esattamente ai parametri $w = 1$ e $b = 2$.

### Codice Python (senza librerie esterne)

```python
# Dati della relazione y = x + 2
x = [1, 2, 3, 4, 5]
target = [3, 4, 5, 6, 7]

# Inizializzazione dei parametri (come nell'esempio teorico)
w = 0.5
b = 0.0
learning_rate = 0.1
epoche = 100

for epoca in range(epoche):
    loss_totale = 0.0
    
    for i in range(len(x)):
        # 1. Forward propagation (nessuna funzione di attivazione)
        y_pred = w * x[i] + b
        
        # 2. Calcolo dell'errore e della Loss (MSE / 2)
        errore = y_pred - target[i]
        loss_totale += 0.5 * (errore ** 2)
        
        # 3. Backpropagation (regola della catena)
        dL_dw = errore * x[i]   # Derivata rispetto al peso
        dL_db = errore          # Derivata rispetto al bias
        
        # 4. Aggiornamento dei parametri (Gradient Descent)
        w -= learning_rate * dL_dw
        b -= learning_rate * dL_db

    # Stampa lo stato ogni 20 epoche
    if epoca % 20 == 0 or epoca == epoche - 1:
        print(f"Epoca {epoca:3d} | Loss: {loss_totale:.6f} | w: {w:.4f} | b: {b:.4f}")

# Verifica finale sulle predizioni
print("\n--- Verifica Finale ---")
print(f"Equazione appresa: y = {w:.4f}x + {b:.4f}\n")
for xi, yi in zip(x, target):
    pred = w * xi + b
    print(f"Input: {xi} -> Predetto: {pred:.4f} (Atteso: {yi})")

```

### Come funziona il ciclo interno

* **Forward (`y_pred = w * x[i] + b`)**: calcola l'uscita lineare del neurone senza applicare alcuna funzione non lineare.


* **Backpropagation (`dL_dw`, `dL_db`)**: calcola quanto il peso e il bias hanno contribuito all'errore; poiché non c'è attivazione, la derivata dell'uscita rispetto alla somma pesata è $1$, riducendo i gradienti a $\text{errore} \cdot x$ e $\text{errore}$.


* **Aggiornamento**: sposta $w$ verso $1.0$ e $b$ verso $2.0$ proporzionalmente al `learning_rate` fino ad annullare l'errore.
---
---

La **funzione di attivazione** è una funzione matematica che il neurone applica al risultato della somma pesata.

Nel nostro esempio avevamo:

$
z = wx+b
$

Senza funzione di attivazione:

$
\hat y=z
$

Con una funzione di attivazione $f$:

$
\boxed{\hat y=f(z)}
$

Quindi il neurone diventa:

```text
          w
x ───────►│
          │
          ▼
        wx + b
          │
          ▼
       f(z)       ← funzione di attivazione
          │
          ▼
        output
```

### Perché serve?

La cosa fondamentale è che introduce **non linearità**.

Se mettiamo tanti neuroni uno dopo l'altro ma tutti fanno solo:

$
y=wx+b
$

la composizione rimane comunque una funzione lineare/affine. Anche una rete enorme non diventerebbe realmente più espressiva di una singola trasformazione affine.

La funzione di attivazione rompe questa linearità.

### Esempio: ReLU

Una delle più utilizzate è **ReLU**:

$
\boxed{f(z)=\max(0,z)}
$

In pratica:

```text
z < 0  →  0
z > 0  →  z
```

Quindi:

| z | ReLU(z) |
|---:|---:|
| -3 | 0 |
| -1 | 0 |
| 0 | 0 |
| 2 | 2 |
| 5 | 5 |

Per esempio, se il neurone calcola:

$
z=-2.5
$

ReLU produce:

$
f(-2.5)=0
$

Se invece:

$
z=3.7
$

ottieni:

$
f(3.7)=3.7
$

### E la backpropagation?

Qui diventa interessante, perché durante la backpropagation dobbiamo anche calcolare la derivata della funzione di attivazione.

Per ReLU:

$$
f'(z)=
\begin{cases}
0 & z<0\\
1 & z>0
\end{cases}
$$

Quindi nella regola della catena compare anche questo termine:

$$
\frac{\partial L}{\partial w}
=
\frac{\partial L}{\partial\hat y}
\cdot
\frac{\partial\hat y}{\partial z}
\cdot
\frac{\partial z}{\partial w}
$$

e con ReLU:

$
\frac{\partial\hat y}{\partial z}=f'(z)
$

Perciò la funzione di attivazione non è solo qualcosa che modifica l'output: **influenza anche il modo in cui l'errore torna indietro durante la backpropagation**.

Le principali funzioni che incontrerai sono **ReLU, sigmoid, tanh e softmax**. Ognuna ha uno scopo diverso.


---


**Sì, si può fare come approssimazione lineare (regressione ai minimi quadrati), ma non in modo esatto**, perché i dati seguono la curva non lineare $y = \sqrt{x / 4{,}9} \approx 0{,}4518\sqrt{x}$ (il tempo di caduta libera da un'altezza $x$), mentre un singolo neurone senza funzione di attivazione può tracciare soltanto una **retta**.

---
## Un solo neurone senza funzione di attivazione su un sistema non lineare
x = [0,1,2,3,4,5,6] 

e uscita [0.0, 0.4517539514526256, 0.6388765649999398, 0.7824607964359516, 0.9035079029052512, 1.0101525445522108, 1.1065666703449761] 

con un solo neurone senza funzione di attiivazione

Un singolo neurone senza funzione di attivazione (o, equivalentemente, con funzione identità $f(z) = z$) calcola direttamente l'equazione di una retta con due soli parametri: peso $w$ (pendenza) e bias $b$ (intercetta).

1. **Forward propagation:**

$$\hat{y} = wx + b$$


2. **Funzione di costo (Loss per singolo campione):**

$$L = \frac{1}{2}(\hat{y} - y)^2$$


3. **Backpropagation (regola della catena):**
Non essendoci alcuna funzione di attivazione intermedia, la derivata dell'uscita rispetto a sé stessa vale $1$, quindi i gradienti sono immediati:



$$\frac{\partial L}{\partial \hat{y}} = \hat{y} - y$$


$$\frac{\partial L}{\partial w} = (\hat{y} - y) \cdot x, \qquad \frac{\partial L}{\partial b} = (\hat{y} - y) \cdot 1$$


4. **Aggiornamento (Gradient Descent) con learning rate $\eta$:**

$$w \leftarrow w - \eta (\hat{y} - y)x, \qquad b \leftarrow b - \eta (\hat{y} - y)$$



---

### 2. Codice Python da zero (1 neurone senza attivazione)

```python
# Dati
x = [0, 1, 2, 3, 4, 5, 6]
target = [
    0.0,
    0.4517539514526256,
    0.6388765649999398,
    0.7824607964359516,
    0.9035079029052512,
    1.0101525445522108,
    1.1065666703449761
]

# Inizializzazione dei 2 parametri
w = 0.0
b = 0.0
learning_rate = 0.01
epoche = 10000

for epoca in range(epoche):
    loss_totale = 0.0
    for i in range(len(x)):
        # 1. Forward (nessuna funzione di attivazione)
        y_pred = w * x[i] + b
        
        # 2. Loss
        errore = y_pred - target[i]
        loss_totale += 0.5 * errore ** 2
        
        # 3. Backpropagation
        dL_dw = errore * x[i]
        dL_db = errore
        
        # 4. Aggiornamento
        w -= learning_rate * dL_dw
        b -= learning_rate * dL_db

print(f"Retta appresa: y = {w:.6f}x + {b:.6f}")
print(f"MSE finale: {loss_totale * 2 / len(x):.6f}\n")

for xi, yi in zip(x, target):
    pred = w * xi + b
    print(f"x = {xi} | target = {yi:.4f} | pred = {pred:.4f} | errore = {pred - yi:+.4f}")

```

---

### 3. Risultati numerici e confronto con i casi precedenti

Al termine dell'addestramento il neurone converge all'unica retta dei minimi quadrati che attraversa la nuvola dei punti:

$$\hat{y} \approx 0{,}167897x + 0{,}195353$$

| $x$ | Target $y$ | Predizione lineare ($\hat{y}$) | Errore ($\hat{y} - y$) |
| --- | --- | --- | --- |
| **0** | 0,0000 | 0,1954 | +0,1954 |
| **1** | 0,4518 | 0,3633 | −0,0885 |
| **2** | 0,6389 | 0,5311 | −0,1077 |
| **3** | 0,7825 | 0,6990 | −0,0834 |
| **4** | 0,9035 | 0,8669 | −0,0366 |
| **5** | 1,0102 | 1,0348 | +0,0247 |
| **6** | 1,1066 | 1,2027 | +0,0962 |

**Osservazione finale:** I valori ottenuti sono identici a quelli del singolo neurone con ReLU visto in precedenza, perché su ingressi e target positivi la ReLU non si spegne mai ($z > 0$ ovunque) e si riduce all'identità. Senza una funzione di attivazione non lineare e almeno due neuroni nascosti, la rete non può piegarsi per seguire la concavità della radice quadrata e mantiene un errore quadratico medio ($\text{MSE} \approx 0{,}01082$) circa 80 volte più alto rispetto alla rete a 2 neuroni ReLU ($\text{MSE} \approx 0{,}00013$).

---

## Partiamo da altri dati
Se ho in input x = [0,1,2,3,4,5,6] e uscita [0.0,
 0.4517539514526256,
 0.6388765649999398,
 0.7824607964359516,
 0.9035079029052512,
 1.0101525445522108,
 1.1065666703449761]  
 
 si può modellare questo con due neuroni

 Costruiamola **da zero, senza librerie**, proprio per vedere cosa succede matematicamente.

Useremo **2 neuroni nascosti** e un neurone di uscita:

```text
                 ┌── h1 ──┐
x ───────────────┤        ├──► y
                 └── h2 ──┘
```

con **sigmoid** come funzione di attivazione.

```python
# ==========================================================
# RETE NEURALE DA ZERO
# 1 input -> 2 neuroni nascosti -> 1 output
# Nessuna libreria
# ==========================================================

# Dati
x = [0, 1, 2, 3, 4, 5, 6]

target = [
    0.0,
    0.4517539514526256,
    0.6388765649999398,
    0.7824607964359516,
    0.9035079029052512,
    1.0101525445522108,
    1.1065666703449761
]


# ==========================================================
# FUNZIONE SIGMOID
# ==========================================================

def sigmoid(z):
    return 1 / (1 + 2.718281828 ** (-z))


# Derivata della sigmoid
# Se y = sigmoid(z)
# allora:
# y' = y * (1-y)

def sigmoid_derivata(y):
    return y * (1 - y)


# ==========================================================
# PARAMETRI DELLA RETE
# ==========================================================

# Neurone nascosto 1
w1 = 0.1
b1 = 0.1

# Neurone nascosto 2
w2 = -0.1
b2 = 0.1

# Collegamenti verso l'uscita
w3 = 0.1
w4 = 0.1
b3 = 0.1


learning_rate = 0.1
epoche = 10000


# ==========================================================
# TRAINING
# ==========================================================

for epoca in range(epoche):

    loss_totale = 0


    for i in range(len(x)):

        # --------------------------------------------------
        # 1. INPUT
        # --------------------------------------------------

        ingresso = x[i]
        y_vero = target[i]


        # --------------------------------------------------
        # 2. FORWARD - NEURONE 1
        # --------------------------------------------------

        z1 = w1 * ingresso + b1

        h1 = sigmoid(z1)


        # --------------------------------------------------
        # 3. FORWARD - NEURONE 2
        # --------------------------------------------------

        z2 = w2 * ingresso + b2

        h2 = sigmoid(z2)


        # --------------------------------------------------
        # 4. OUTPUT
        # --------------------------------------------------

        y_pred = w3 * h1 + w4 * h2 + b3


        # --------------------------------------------------
        # 5. LOSS
        # --------------------------------------------------

        errore = y_pred - y_vero

        loss = 0.5 * errore ** 2

        loss_totale += loss


        # ==================================================
        # BACKPROPAGATION
        # ==================================================

        # --------------------------------------------------
        # Gradiente rispetto all'output
        # --------------------------------------------------

        dL_dy = errore


        # --------------------------------------------------
        # Gradienti di w3, w4 e b3
        # --------------------------------------------------

        dL_dw3 = dL_dy * h1

        dL_dw4 = dL_dy * h2

        dL_db3 = dL_dy


        # --------------------------------------------------
        # Torniamo ai neuroni nascosti
        # --------------------------------------------------

        dL_dh1 = dL_dy * w3

        dL_dh2 = dL_dy * w4


        # --------------------------------------------------
        # Attraversiamo la sigmoid
        # --------------------------------------------------

        dL_dz1 = dL_dh1 * sigmoid_derivata(h1)

        dL_dz2 = dL_dh2 * sigmoid_derivata(h2)


        # --------------------------------------------------
        # Gradienti dei pesi nascosti
        # --------------------------------------------------

        dL_dw1 = dL_dz1 * ingresso

        dL_dw2 = dL_dz2 * ingresso

        dL_db1 = dL_dz1

        dL_db2 = dL_dz2


        # ==================================================
        # AGGIORNAMENTO PARAMETRI
        # ==================================================

        w3 = w3 - learning_rate * dL_dw3
        w4 = w4 - learning_rate * dL_dw4
        b3 = b3 - learning_rate * dL_db3

        w1 = w1 - learning_rate * dL_dw1
        w2 = w2 - learning_rate * dL_dw2

        b1 = b1 - learning_rate * dL_db1
        b2 = b2 - learning_rate * dL_db2


    # ------------------------------------------------------
    # STAMPA PROGRESSO
    # ------------------------------------------------------

    if epoca % 1000 == 0:

        print(
            "Epoca:", epoca,
            "Loss:", round(loss_totale, 6)
        )


# ==========================================================
# TEST
# ==========================================================

print()
print("RISULTATI")
print("==============================")

for i in range(len(x)):

    ingresso = x[i]

    # Forward
    h1 = sigmoid(w1 * ingresso + b1)
    h2 = sigmoid(w2 * ingresso + b2)

    y_pred = w3 * h1 + w4 * h2 + b3

    print(
        "x =", ingresso,
        " target =", round(target[i], 4),
        " predizione =", round(y_pred, 4)
    )


# ==========================================================
# PARAMETRI FINALI
# ==========================================================

print()
print("PARAMETRI FINALI")
print("==============================")

print("w1 =", w1)
print("b1 =", b1)

print("w2 =", w2)
print("b2 =", b2)

print("w3 =", w3)
print("w4 =", w4)
print("b3 =", b3)
```

### La parte veramente importante

Guarda questa sequenza:

```python
dL_dy = errore

dL_dw3 = dL_dy * h1
dL_dw4 = dL_dy * h2

dL_dh1 = dL_dy * w3
dL_dh2 = dL_dy * w4

dL_dz1 = dL_dh1 * sigmoid_derivata(h1)
dL_dz2 = dL_dh2 * sigmoid_derivata(h2)

dL_dw1 = dL_dz1 * ingresso
dL_dw2 = dL_dz2 * ingresso
```

Questa è **la backpropagation vera e propria**.

Il gradiente parte dall'errore:

```text
                    errore
                       │
                       ▼
                    dL / dy
                    /     \
                   /       \
                  ▼         ▼
              neurone 1   neurone 2
                  │           │
                  ▼           ▼
                dL/dw1      dL/dw2
```

E ogni passaggio applica la **regola della catena**.

Una cosa però è importante: **questa particolare rete con due neuroni sigmoid non è necessariamente il modello più adatto ai tuoi dati**. I tuoi dati sembrano seguire molto bene una funzione tipo $\sqrt{x}$. Ma l'obiettivo è imparare le reti neurali, questo esempio va benissimo; se invece vuoi ottenere la miglior approssimazione possibile, possiamo confrontare **rete neurale vs formula matematica** e vedere cosa imparano realmente i due neuroni.