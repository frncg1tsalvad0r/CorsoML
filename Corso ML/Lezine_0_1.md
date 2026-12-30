```python
import numpy as np

x = np.array([0, 1, 2, 3, 4, 5, 6], dtype=float)
y = np.array([0.0, 0.4517539514526256, 0.6388765649999398, 0.7824607964359516, 0.9035079029052512, 1.0101525445522108, 1.1065666703449761])

# Check ratios / powers
print("y / sqrt(x) for x>0:", y[1:] / np.sqrt(x[1:]))
print("y^2 / x for x>0:", (y[1:]**2) / x[1:])
# Wait: 0.4517539514526256^2 = 0.20408163265306123 = 1 / 4.9!
print("1 / (y^2 / x):", x[1:] / (y[1:]**2))


```

```text
y / sqrt(x) for x>0: [0.45175395 0.45175395 0.45175395 0.45175395 0.45175395 0.45175395]
y^2 / x for x>0: [0.20408163 0.20408163 0.20408163 0.20408163 0.20408163 0.20408163]
1 / (y^2 / x): [4.9 4.9 4.9 4.9 4.9 4.9]


```

```python
from scipy.optimize import minimize

# 1. Linear neuron: y_hat = w*x + b
w_lin, b_lin = np.polyfit(x, y, 1)
y_lin = w_lin * x + b_lin
mse_lin = np.mean((y_lin - y)**2)
print(f"Linear: w={w_lin:.6f}, b={b_lin:.6f}, MSE={mse_lin:.6f}")
for xi, yi, ypi in zip(x, y, y_lin):
    print(f"  x={int(xi)}: target={yi:.4f}, pred={ypi:.4f}, err={ypi-yi:+.4f}")

# 2. Standard Sigmoid neuron: y_hat = 1 / (1 + exp(-(w*x + b)))
def sig(z): return 1 / (1 + np.exp(-z))
res_sig = minimize(lambda p: np.mean((sig(p[0]*x + p[1]) - y)**2), [0.5, -1.0])
w_sig, b_sig = res_sig.x
y_sig = sig(w_sig * x + b_sig)
print(f"\nStandard Sigmoid: w={w_sig:.6f}, b={b_sig:.6f}, MSE={res_sig.fun:.6f}")
for xi, yi, ypi in zip(x, y, y_sig):
    print(f"  x={int(xi)}: target={yi:.4f}, pred={ypi:.4f}, err={ypi-yi:+.4f}")


```

```text
Linear: w=0.167897, b=0.195353, MSE=0.010822
  x=0: target=0.0000, pred=0.1954, err=+0.1954
  x=1: target=0.4518, pred=0.3633, err=-0.0885
  x=2: target=0.6389, pred=0.5311, err=-0.1077
  x=3: target=0.7825, pred=0.6990, err=-0.0834
  x=4: target=0.9035, pred=0.8669, err=-0.0366
  x=5: target=1.0102, pred=1.0348, err=+0.0247
  x=6: target=1.1066, pred=1.2027, err=+0.0962

Standard Sigmoid: w=1.178166, b=-1.821887, MSE=0.007187
  x=0: target=0.0000, pred=0.1392, err=+0.1392
  x=1: target=0.4518, pred=0.3444, err=-0.1073
  x=2: target=0.6389, pred=0.6305, err=-0.0084
  x=3: target=0.7825, pred=0.8472, err=+0.0647
  x=4: target=0.9035, pred=0.9474, err=+0.0439
  x=5: target=1.0102, pred=0.9832, err=-0.0270
  x=6: target=1.1066, pred=0.9948, err=-0.1118


```

**Sì, si può fare come approssimazione, ma non in modo esatto** usando un solo neurone con le funzioni di attivazione standard (lineare, ReLU, sigmoide o $\tanh$).

Osservando i valori dell'uscita, si nota che i dati non sono casuali, ma seguono esattamente la legge fisica del tempo di caduta libera da un'altezza $x$ (con $g = 9{,}8\text{ m/s}^2$):

$$y = \sqrt{\frac{2x}{9{,}8}} = \sqrt{\frac{x}{4{,}9}} \approx 0{,}4518\sqrt{x}$$

Poiché la funzione $\sqrt{x}$ ha una **curvatura infinita** nell'origine (pendenza verticale in $x = 0$) e poi cresce in modo concavo senza mai appiattirsi del tutto, un singolo neurone standard incontra limiti strutturali ben precisi.

---

### 1. Cosa succede con un solo neurone (a seconda dell'attivazione)

Un singolo neurone con un ingresso $x$ calcola sempre prima la combinazione lineare $z = wx + b$ e poi applica una funzione di attivazione $f(z)$:

$$\hat{y} = f(wx + b)$$

* **Neurone lineare ($\hat{y} = wx + b$) o ReLU ($\hat{y} = \max(0, wx + b)$):** Poiché gli ingressi $x$ sono tutti $\ge 0$, la ReLU coincide con la retta nel tratto positivo. Il neurone può tracciare soltanto una **retta** che taglia la curva a metà: sovrastima il punto iniziale ($x=0$), sottostima la parte centrale ($x=1,2,3$) e sovrastima di nuovo alla fine ($x=6$). I parametri ottimi sono $w \approx 0{,}1679$ e $b \approx 0{,}1954$ (errore quadratico medio $\text{MSE} \approx 0{,}0108$).


* **Neurone con sigmoide ($\hat{y} = \sigma(wx + b)$):** La sigmoide introduce non linearità, ma ha due limiti: è una curva a "S" (prima convessa e poi concava, mentre $\sqrt{x}$ è sempre concava) ed è **limitata superiormente a $1$** ($\sigma(z) < 1$), quindi non potrà mai raggiungere i valori $1{,}0102$ (per $x=5$) e $1{,}1066$ (per $x=6$). I parametri ottimi sono $w \approx 1{,}1782$ e $b \approx -1{,}8219$ ($\text{MSE} \approx 0{,}0072$).
* **Neurone con attivazione radice ($\hat{y} = \sqrt{\max(0, wx + b)}$):** Se invece si sceglie una funzione di attivazione coerente con la fisica del problema, **basta un solo neurone** per apprendere la legge esatta con errore nullo, convergendo a $w = \frac{1}{4{,}9} \approx 0{,}20408$ e $b = 0$.

| $x$ | Target $y$ | 1 Neurone Lineare ($\hat{y} = 0{,}1679x + 0{,}1954$) | Errore Lineare | 1 Neurone Sigmoide ($\hat{y} = \sigma(1{,}1782x - 1{,}8219)$) | Errore Sigmoide |
| --- | --- | --- | --- | --- | --- |
| **0** | 0,0000 | 0,1954 | +0,1954 | 0,1392 | +0,1392 |
| **1** | 0,4518 | 0,3633 | −0,0885 | 0,3444 | −0,1073 |
| **2** | 0,6389 | 0,5311 | −0,1077 | 0,6305 | −0,0084 |
| **3** | 0,7825 | 0,6990 | −0,0834 | 0,8472 | +0,0647 |
| **4** | 0,9035 | 0,8669 | −0,0366 | 0,9474 | +0,0439 |
| **5** | 1,0102 | 1,0348 | +0,0247 | 0,9832 | −0,0270 |
| **6** | 1,1066 | 1,2027 | +0,0962 | 0,9948 | −0,1118 |

---

### 2. Trattazione matematica (Forward, Loss e Backpropagation)

Prendendo il caso del singolo neurone con funzione di attivazione sigmoide $\sigma(z) = \frac{1}{1 + e^{-z}}$, i passaggi dell'addestramento sono:

1. **Forward propagation:**

$$z = wx + b, \qquad \hat{y} = \sigma(z)$$


2. **Funzione di costo (Loss per singolo campione):**

$$L = \frac{1}{2}(\hat{y} - y)^2$$


3. **Backpropagation (regola della catena):**
Sapendo che $\frac{\partial L}{\partial \hat{y}} = \hat{y} - y$ e che la derivata della sigmoide è $\sigma'(z) = \hat{y}(1 - \hat{y})$, il gradiente rispetto a $z$ vale:



$$\frac{\partial L}{\partial z} = (\hat{y} - y) \cdot \hat{y}(1 - \hat{y})$$



Da cui si ricavano i gradienti dei due parametri:



$$\frac{\partial L}{\partial w} = \frac{\partial L}{\partial z} \cdot x, \qquad \frac{\partial L}{\partial b} = \frac{\partial L}{\partial z}$$


4. **Aggiornamento (Gradient Descent) con learning rate $\eta$:**

$$w \leftarrow w - \eta \frac{\partial L}{\partial w}, \qquad b \leftarrow b - \eta \frac{\partial L}{\partial b}$$



(Nel caso lineare $\hat{y} = z$, la derivata dell'attivazione vale $1$, quindi $\frac{\partial L}{\partial z} = \hat{y} - y$).

---

### 3. Implementazione in Python da zero (1 solo neurone)

Il seguente script addestra un singolo neurone sigmoide sui tuoi 7 punti senza usare librerie esterne:

```python
import math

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

def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z))

# Inizializzazione dei 2 soli parametri del neurone
w = 0.5
b = -1.0
learning_rate = 0.05
epoche = 20000

for epoca in range(epoche):
    loss_totale = 0.0
    for i in range(len(x)):
        # 1. Forward
        z = w * x[i] + b
        y_pred = sigmoid(z)
        
        # 2. Loss
        errore = y_pred - target[i]
        loss_totale += 0.5 * errore ** 2
        
        # 3. Backpropagation
        dL_dy = errore
        dL_dz = dL_dy * (y_pred * (1.0 - y_pred))
        dL_dw = dL_dz * x[i]
        dL_db = dL_dz
        
        # 4. Aggiornamento
        w -= learning_rate * dL_dw
        b -= learning_rate * dL_db

print(f"Parametri appresi: w = {w:.6f}, b = {b:.6f}")
print(f"MSE finale: {loss_totale * 2 / len(x):.6f}\n")

for xi, yi in zip(x, target):
    pred = sigmoid(w * xi + b)
    print(f"x = {xi} | target = {yi:.4f} | pred = {pred:.4f} | errore = {pred - yi:+.4f}")

```

In sintesi, un singolo neurone standard riesce a catturare l'andamento crescente dei dati con un errore medio intorno a $0{,}07\text{–}0{,}10$, ma per seguire fedelmente una curva non lineare che supera il valore $1$ senza saturare serve almeno uno **strato nascosto** (come una rete a 2 neuroni nascosti + 1 neurone lineare di uscita, dove l'uscita finale non è vincolata all'intervallo $(0, 1)$).

Vuoi vedere il confronto grafico e numerico tra questo singolo neurone e una piccola rete con strato nascosto?

```python
import numpy as np

x = np.array([0, 1, 2, 3, 4, 5, 6], dtype=float)
y = np.array([0.0, 0.4517539514526256, 0.6388765649999398, 0.7824607964359516, 0.9035079029052512, 1.0101525445522108, 1.1065666703449761])

# Check ratios / powers
print("y / sqrt(x) for x>0:", y[1:] / np.sqrt(x[1:]))
print("y^2 / x for x>0:", (y[1:]**2) / x[1:])
# Wait: 0.4517539514526256^2 = 0.20408163265306123 = 1 / 4.9!
print("1 / (y^2 / x):", x[1:] / (y[1:]**2))


```

```text
y / sqrt(x) for x>0: [0.45175395 0.45175395 0.45175395 0.45175395 0.45175395 0.45175395]
y^2 / x for x>0: [0.20408163 0.20408163 0.20408163 0.20408163 0.20408163 0.20408163]
1 / (y^2 / x): [4.9 4.9 4.9 4.9 4.9 4.9]


```

```python
from scipy.optimize import minimize

# 1. Linear neuron: y_hat = w*x + b
w_lin, b_lin = np.polyfit(x, y, 1)
y_lin = w_lin * x + b_lin
mse_lin = np.mean((y_lin - y)**2)
print(f"Linear: w={w_lin:.6f}, b={b_lin:.6f}, MSE={mse_lin:.6f}")
for xi, yi, ypi in zip(x, y, y_lin):
    print(f"  x={int(xi)}: target={yi:.4f}, pred={ypi:.4f}, err={ypi-yi:+.4f}")

# 2. Standard Sigmoid neuron: y_hat = 1 / (1 + exp(-(w*x + b)))
def sig(z): return 1 / (1 + np.exp(-z))
res_sig = minimize(lambda p: np.mean((sig(p[0]*x + p[1]) - y)**2), [0.5, -1.0])
w_sig, b_sig = res_sig.x
y_sig = sig(w_sig * x + b_sig)
print(f"\nStandard Sigmoid: w={w_sig:.6f}, b={b_sig:.6f}, MSE={res_sig.fun:.6f}")
for xi, yi, ypi in zip(x, y, y_sig):
    print(f"  x={int(xi)}: target={yi:.4f}, pred={ypi:.4f}, err={ypi-yi:+.4f}")


```

```text
Linear: w=0.167897, b=0.195353, MSE=0.010822
  x=0: target=0.0000, pred=0.1954, err=+0.1954
  x=1: target=0.4518, pred=0.3633, err=-0.0885
  x=2: target=0.6389, pred=0.5311, err=-0.1077
  x=3: target=0.7825, pred=0.6990, err=-0.0834
  x=4: target=0.9035, pred=0.8669, err=-0.0366
  x=5: target=1.0102, pred=1.0348, err=+0.0247
  x=6: target=1.1066, pred=1.2027, err=+0.0962

Standard Sigmoid: w=1.178166, b=-1.821887, MSE=0.007187
  x=0: target=0.0000, pred=0.1392, err=+0.1392
  x=1: target=0.4518, pred=0.3444, err=-0.1073
  x=2: target=0.6389, pred=0.6305, err=-0.0084
  x=3: target=0.7825, pred=0.8472, err=+0.0647
  x=4: target=0.9035, pred=0.9474, err=+0.0439
  x=5: target=1.0102, pred=0.9832, err=-0.0270
  x=6: target=1.1066, pred=0.9948, err=-0.1118


```

**Sì, si può fare come approssimazione, ma non in modo esatto** usando un solo neurone con le funzioni di attivazione standard (lineare, ReLU, sigmoide o $\tanh$).

Osservando i valori dell'uscita, si nota che i dati non sono casuali, ma seguono esattamente la legge fisica del tempo di caduta libera da un'altezza $x$ (con $g = 9{,}8\text{ m/s}^2$):

$$y = \sqrt{\frac{2x}{9{,}8}} = \sqrt{\frac{x}{4{,}9}} \approx 0{,}4518\sqrt{x}$$

Poiché la funzione $\sqrt{x}$ ha una **curvatura infinita** nell'origine (pendenza verticale in $x = 0$) e poi cresce in modo concavo senza mai appiattirsi del tutto, un singolo neurone standard incontra limiti strutturali ben precisi.

---

### 1. Cosa succede con un solo neurone (a seconda dell'attivazione)

Un singolo neurone con un ingresso $x$ calcola sempre prima la combinazione lineare $z = wx + b$ e poi applica una funzione di attivazione $f(z)$:

$$\hat{y} = f(wx + b)$$

* **Neurone lineare ($\hat{y} = wx + b$) o ReLU ($\hat{y} = \max(0, wx + b)$):** Poiché gli ingressi $x$ sono tutti $\ge 0$, la ReLU coincide con la retta nel tratto positivo. Il neurone può tracciare soltanto una **retta** che taglia la curva a metà: sovrastima il punto iniziale ($x=0$), sottostima la parte centrale ($x=1,2,3$) e sovrastima di nuovo alla fine ($x=6$). I parametri ottimi sono $w \approx 0{,}1679$ e $b \approx 0{,}1954$ (errore quadratico medio $\text{MSE} \approx 0{,}0108$).


* **Neurone con sigmoide ($\hat{y} = \sigma(wx + b)$):** La sigmoide introduce non linearità, ma ha due limiti: è una curva a "S" (prima convessa e poi concava, mentre $\sqrt{x}$ è sempre concava) ed è **limitata superiormente a $1$** ($\sigma(z) < 1$), quindi non potrà mai raggiungere i valori $1{,}0102$ (per $x=5$) e $1{,}1066$ (per $x=6$). I parametri ottimi sono $w \approx 1{,}1782$ e $b \approx -1{,}8219$ ($\text{MSE} \approx 0{,}0072$).
* **Neurone con attivazione radice ($\hat{y} = \sqrt{\max(0, wx + b)}$):** Se invece si sceglie una funzione di attivazione coerente con la fisica del problema, **basta un solo neurone** per apprendere la legge esatta con errore nullo, convergendo a $w = \frac{1}{4{,}9} \approx 0{,}20408$ e $b = 0$.

| $x$ | Target $y$ | 1 Neurone Lineare ($\hat{y} = 0{,}1679x + 0{,}1954$) | Errore Lineare | 1 Neurone Sigmoide ($\hat{y} = \sigma(1{,}1782x - 1{,}8219)$) | Errore Sigmoide |
| --- | --- | --- | --- | --- | --- |
| **0** | 0,0000 | 0,1954 | +0,1954 | 0,1392 | +0,1392 |
| **1** | 0,4518 | 0,3633 | −0,0885 | 0,3444 | −0,1073 |
| **2** | 0,6389 | 0,5311 | −0,1077 | 0,6305 | −0,0084 |
| **3** | 0,7825 | 0,6990 | −0,0834 | 0,8472 | +0,0647 |
| **4** | 0,9035 | 0,8669 | −0,0366 | 0,9474 | +0,0439 |
| **5** | 1,0102 | 1,0348 | +0,0247 | 0,9832 | −0,0270 |
| **6** | 1,1066 | 1,2027 | +0,0962 | 0,9948 | −0,1118 |

---

### 2. Trattazione matematica (Forward, Loss e Backpropagation)

Prendendo il caso del singolo neurone con funzione di attivazione sigmoide $\sigma(z) = \frac{1}{1 + e^{-z}}$, i passaggi dell'addestramento sono:

1. **Forward propagation:**

$$z = wx + b, \qquad \hat{y} = \sigma(z)$$


2. **Funzione di costo (Loss per singolo campione):**

$$L = \frac{1}{2}(\hat{y} - y)^2$$


3. **Backpropagation (regola della catena):**
Sapendo che $\frac{\partial L}{\partial \hat{y}} = \hat{y} - y$ e che la derivata della sigmoide è $\sigma'(z) = \hat{y}(1 - \hat{y})$, il gradiente rispetto a $z$ vale:



$$\frac{\partial L}{\partial z} = (\hat{y} - y) \cdot \hat{y}(1 - \hat{y})$$



Da cui si ricavano i gradienti dei due parametri:



$$\frac{\partial L}{\partial w} = \frac{\partial L}{\partial z} \cdot x, \qquad \frac{\partial L}{\partial b} = \frac{\partial L}{\partial z}$$


4. **Aggiornamento (Gradient Descent) con learning rate $\eta$:**

$$w \leftarrow w - \eta \frac{\partial L}{\partial w}, \qquad b \leftarrow b - \eta \frac{\partial L}{\partial b}$$



(Nel caso lineare $\hat{y} = z$, la derivata dell'attivazione vale $1$, quindi $\frac{\partial L}{\partial z} = \hat{y} - y$).

---

### 3. Implementazione in Python da zero (1 solo neurone)

Il seguente script addestra un singolo neurone sigmoide sui tuoi 7 punti senza usare librerie esterne:

```python
import math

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

def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z))

# Inizializzazione dei 2 soli parametri del neurone
w = 0.5
b = -1.0
learning_rate = 0.05
epoche = 20000

for epoca in range(epoche):
    loss_totale = 0.0
    for i in range(len(x)):
        # 1. Forward
        z = w * x[i] + b
        y_pred = sigmoid(z)
        
        # 2. Loss
        errore = y_pred - target[i]
        loss_totale += 0.5 * errore ** 2
        
        # 3. Backpropagation
        dL_dy = errore
        dL_dz = dL_dy * (y_pred * (1.0 - y_pred))
        dL_dw = dL_dz * x[i]
        dL_db = dL_dz
        
        # 4. Aggiornamento
        w -= learning_rate * dL_dw
        b -= learning_rate * dL_db

print(f"Parametri appresi: w = {w:.6f}, b = {b:.6f}")
print(f"MSE finale: {loss_totale * 2 / len(x):.6f}\n")

for xi, yi in zip(x, target):
    pred = sigmoid(w * xi + b)
    print(f"x = {xi} | target = {yi:.4f} | pred = {pred:.4f} | errore = {pred - yi:+.4f}")

```

In sintesi, un singolo neurone standard riesce a catturare l'andamento crescente dei dati con un errore medio intorno a $0{,}07\text{–}0{,}10$, ma per seguire fedelmente una curva non lineare che supera il valore $1$ senza saturare serve almeno uno **strato nascosto** (come una rete a 2 neuroni nascosti + 1 neurone lineare di uscita, dove l'uscita finale non è vincolata all'intervallo $(0, 1)$).

Vuoi vedere il confronto grafico e numerico tra questo singolo neurone e una piccola rete con strato nascosto?

Sostituendo la sigmoide con la **ReLU** (*Rectified Linear Unit*), il singolo neurone calcola prima la combinazione lineare $z = wx + b$ e poi azzera eventuali valori negativi:

$$\hat{y} = \text{ReLU}(z) = \max(0, z)$$

---

### 1. Passaggi matematici con ReLU

1. **Forward propagation:**

$$z = wx + b, \qquad \hat{y} = \max(0, z)$$


2. **Loss (errore quadratico per singolo campione):**

$$L = \frac{1}{2}(\hat{y} - y)^2$$


3. **Backpropagation (regola della catena):**
La derivata della ReLU vale $1$ quando il neurone è attivo ($z > 0$) e $0$ quando è spento ($z \le 0$):



$$\text{ReLU}'(z) = \begin{cases} 1 & \text{se } z > 0 \\ 0 & \text{se } z \le 0 \end{cases}$$


Moltiplicando lungo la catena, il gradiente rispetto a $z$ diventa:



$$\frac{\partial L}{\partial z} = (\hat{y} - y) \cdot \text{ReLU}'(z) = \begin{cases} \hat{y} - y & \text{se } z > 0 \\ 0 & \text{se } z \le 0 \end{cases}$$


Da cui i gradienti dei parametri:



$$\frac{\partial L}{\partial w} = \frac{\partial L}{\partial z} \cdot x, \qquad \frac{\partial L}{\partial b} = \frac{\partial L}{\partial z}$$


4. **Aggiornamento (Gradient Descent):**

$$w \leftarrow w - \eta \frac{\partial L}{\partial w}, \qquad b \leftarrow b - \eta \frac{\partial L}{\partial b}$$



---

### 2. Codice Python da zero (1 neurone con ReLU)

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

# Funzione ReLU e sua derivata
def relu(z):
    return z if z > 0 else 0.0

def relu_derivata(z):
    return 1.0 if z > 0 else 0.0

# Inizializzazione (scegliamo valori positivi per evitare il "dying ReLU")
w = 0.2
b = 0.1
learning_rate = 0.01
epoche = 10000

for epoca in range(epoche):
    loss_totale = 0.0
    for i in range(len(x)):
        # 1. Forward
        z = w * x[i] + b
        y_pred = relu(z)
        
        # 2. Loss
        errore = y_pred - target[i]
        loss_totale += 0.5 * errore ** 2
        
        # 3. Backpropagation
        dL_dy = errore
        dL_dz = dL_dy * relu_derivata(z)
        dL_dw = dL_dz * x[i]
        dL_db = dL_dz
        
        # 4. Aggiornamento
        w -= learning_rate * dL_dw
        b -= learning_rate * dL_db

print(f"Parametri appresi: w = {w:.6f}, b = {b:.6f}")
print(f"MSE finale: {loss_totale * 2 / len(x):.6f}\n")

for xi, yi in zip(x, target):
    pred = relu(w * xi + b)
    print(f"x = {xi} | target = {yi:.4f} | pred = {pred:.4f} | errore = {pred - yi:+.4f}")

```

---

### 3. Risultati e comportamento particolare della ReLU

A differenza della sigmoide, la ReLU **non satura verso l'alto**, quindi supera senza problemi il valore $1$ per $x = 5$ e $x = 6$. Tuttavia, poiché tutti i punti di ingresso hanno $x \ge 0$ e tutti i target hanno $y \ge 0$, il neurone converge nella regione in cui $z = wx + b > 0$ per ogni dato ($w \approx 0{,}1679$, $b \approx 0{,}1954$), comportandosi esattamente come una retta:

| $x$ | Target $y$ | Predizione ReLU ($\hat{y}$) | Errore ($\hat{y} - y$) |
| --- | --- | --- | --- |
| **0** | 0,0000 | 0,1954 | +0,1954 |
| **1** | 0,4518 | 0,3633 | −0,0885 |
| **2** | 0,6389 | 0,5311 | −0,1077 |
| **3** | 0,7825 | 0,6990 | −0,0834 |
| **4** | 0,9035 | 0,8669 | −0,0366 |
| **5** | 1,0102 | 1,0348 | +0,0247 |
| **6** | 1,1066 | 1,2027 | +0,0962 |

**Nota pratica importante (Dying ReLU):** Con un solo neurone ReLU bisogna fare attenzione all'inizializzazione e al learning rate. Se durante un aggiornamento $w$ e $b$ diventano entrambi negativi, per ogni $x \ge 0$ si avrà $z \le 0$: la derivata $\text{ReLU}'(z)$ diventerà $0$ su tutti i punti e il neurone smetterà definitivamente di aggiornarsi ("neurone morto"). Per piegare davvero la retta e seguire la radice quadrata servono più neuroni ReLU in uno strato nascosto, ciascuno con un proprio punto di "ginocchio" ($z = 0$) a una diversa ascissa $x = -b/w$.

Vuoi provare a costruire lo strato nascosto con 2 o 3 neuroni ReLU per vedere come spezzano la curva e riducono l'errore?

```python
import numpy as np

x = np.array([0, 1, 2, 3, 4, 5, 6], dtype=float)
y = np.array([0.0, 0.4517539514526256, 0.6388765649999398, 0.7824607964359516, 0.9035079029052512, 1.0101525445522108, 1.1065666703449761])

# Pure Python training loop simulation for 3 ReLU hidden neurons -> 1 linear output neuron
def train_relu_net(epochs=30000, lr=0.01):
    # Initialize weights carefully so all 3 neurons are active over different parts of [0, 6]
    # Neuron 1: active from x >= 0 (knee at x = 0)
    w1, b1 = 0.5, 0.0
    # Neuron 2: knee around x = 1
    w2, b2 = -0.3, 0.3
    # Neuron 3: knee around x = 3
    w3, b3 = -0.2, 0.6
    
    # Output weights
    v1, v2, v3, b_out = 0.5, -0.5, -0.5, 0.0
    
    for ep in range(epochs):
        loss_tot = 0.0
        for i in range(len(x)):
            xi, yi = x[i], y[i]
            # Forward
            z1 = w1 * xi + b1
            h1 = z1 if z1 > 0 else 0.0
            
            z2 = w2 * xi + b2
            h2 = z2 if z2 > 0 else 0.0
            
            z3 = w3 * xi + b3
            h3 = z3 if z3 > 0 else 0.0
            
            y_pred = v1 * h1 + v2 * h2 + v3 * h3 + b_out
            
            err = y_pred - yi
            loss_tot += 0.5 * err ** 2
            
            # Backprop
            dL_dy = err
            
            dL_dv1 = dL_dy * h1
            dL_dv2 = dL_dy * h2
            dL_dv3 = dL_dy * h3
            dL_dbout = dL_dy
            
            dL_dz1 = (dL_dy * v1) if z1 > 0 else 0.0
            dL_dz2 = (dL_dy * v2) if z2 > 0 else 0.0
            dL_dz3 = (dL_dy * v3) if z3 > 0 else 0.0
            
            dL_dw1, dL_db1 = dL_dz1 * xi, dL_dz1
            dL_dw2, dL_db2 = dL_dz2 * xi, dL_dz2
            dL_dw3, dL_db3 = dL_dz3 * xi, dL_dz3
            
            v1 -= lr * dL_dv1
            v2 -= lr * dL_dv2
            v3 -= lr * dL_dv3
            b_out -= lr * dL_dbout
            
            w1 -= lr * dL_dw1
            b1 -= lr * dL_db1
            w2 -= lr * dL_dw2
            b2 -= lr * dL_db2
            w3 -= lr * dL_dw3
            b3 -= lr * dL_db3
            
    mse = loss_tot * 2 / len(x)
    print(f"MSE: {mse:.8f}")
    print(f"w1={w1:.4f}, b1={b1:.4f}, v1={v1:.4f}")
    print(f"w2={w2:.4f}, b2={b2:.4f}, v2={v2:.4f}")
    print(f"w3={w3:.4f}, b3={b3:.4f}, v3={v3:.4f}")
    print(f"b_out={b_out:.4f}")
    for xi, yi in zip(x, y):
        h1 = max(0.0, w1*xi + b1)
        h2 = max(0.0, w2*xi + b2)
        h3 = max(0.0, w3*xi + b3)
        yp = v1*h1 + v2*h2 + v3*h3 + b_out
        print(f"x={int(xi)}: target={yi:.4f}, pred={yp:.4f}, err={yp-yi:+.4f}")

train_relu_net()


```

```text
MSE: 0.00012957
w1=0.3256, b1=0.1451, v1=0.3559
w2=-0.3167, b2=0.3351, v2=-0.5316
w3=-0.3477, b3=0.5113, v3=-0.4818
b_out=0.3729
x=0: target=0.0000, pred=-0.0000, err=-0.0000
x=1: target=0.4518, pred=0.4518, err=-0.0000
x=2: target=0.6389, pred=0.6562, err=+0.0173
x=3: target=0.7825, pred=0.7721, err=-0.0104
x=4: target=0.9035, pred=0.8880, err=-0.0155
x=5: target=1.0102, pred=1.0038, err=-0.0063
x=6: target=1.1066, pred=1.1197, err=+0.0131


```

Costruiamo una rete con **1 ingresso $\rightarrow$ 3 neuroni nascosti ReLU $\rightarrow$ 1 uscita lineare**:

```text
                 ┌── h1 (ReLU) ──┐
                 │               │
x ───────────────┼── h2 (ReLU) ──┼──► ŷ (lineare)
                 │               │
                 └── h3 (ReLU) ──┘

```

### Come funziona geometricamente

Ogni neurone ReLU produce una semiretta che si "accende" o si "spegne" in un preciso punto dell'asse $x$ (dove $w_k x + b_k = 0$). Sommandoli nell'uscita finale:

$$\hat{y} = v_1 h_1 + v_2 h_2 + v_3 h_3 + b_{\text{out}}$$

la rete costruisce una **spezzata (funzione lineare a tratti)** con più gomiti che segue fedelmente la curvatura di $\sqrt{x/4{,}9}$, senza saturare verso l'alto e senza richiedere funzioni esponenziali.

---

### Codice Python da zero (3 neuroni nascosti ReLU)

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

def relu(z):
    return z if z > 0 else 0.0

def relu_derivata(z):
    return 1.0 if z > 0 else 0.0

# Inizializzazione dei 3 neuroni nascosti (ginocchi distribuiti su [0, 6])
w1, b1 = 0.5, 0.0     # attivo per x > 0
w2, b2 = -0.3, 0.3    # attivo per x < 1
w3, b3 = -0.2, 0.6    # attivo per x < 3

# Pesi dello strato di uscita
v1, v2, v3 = 0.5, -0.5, -0.5
b_out = 0.0

learning_rate = 0.01
epoche = 30000

for epoca in range(epoche):
    loss_totale = 0.0
    for i in range(len(x)):
        xi = x[i]
        yi = target[i]

        # 1. FORWARD
        z1 = w1 * xi + b1
        h1 = relu(z1)

        z2 = w2 * xi + b2
        h2 = relu(z2)

        z3 = w3 * xi + b3
        h3 = relu(z3)

        y_pred = v1 * h1 + v2 * h2 + v3 * h3 + b_out

        # 2. LOSS
        errore = y_pred - yi
        loss_totale += 0.5 * errore ** 2

        # 3. BACKPROPAGATION
        dL_dy = errore

        # Gradienti strato di uscita
        dL_dv1 = dL_dy * h1
        dL_dv2 = dL_dy * h2
        dL_dv3 = dL_dy * h3
        dL_dbout = dL_dy

        # Propagazione attraverso le ReLU nascoste
        dL_dz1 = (dL_dy * v1) * relu_derivata(z1)
        dL_dz2 = (dL_dy * v2) * relu_derivata(z2)
        dL_dz3 = (dL_dy * v3) * relu_derivata(z3)

        # Gradienti strato nascosto
        dL_dw1, dL_db1 = dL_dz1 * xi, dL_dz1
        dL_dw2, dL_db2 = dL_dz2 * xi, dL_dz2
        dL_dw3, dL_db3 = dL_dz3 * xi, dL_dz3

        # 4. AGGIORNAMENTO PARAMETRI
        v1 -= learning_rate * dL_dv1
        v2 -= learning_rate * dL_dv2
        v3 -= learning_rate * dL_dv3
        b_out -= learning_rate * dL_dbout

        w1 -= learning_rate * dL_dw1
        b1 -= learning_rate * dL_db1
        w2 -= learning_rate * dL_dw2
        b2 -= learning_rate * dL_db2
        w3 -= learning_rate * dL_dw3
        b3 -= learning_rate * dL_db3

print(f"MSE finale: {loss_totale * 2 / len(x):.8f}\n")
for xi, yi in zip(x, target):
    h1 = relu(w1 * xi + b1)
    h2 = relu(w2 * xi + b2)
    h3 = relu(w3 * xi + b3)
    pred = v1 * h1 + v2 * h2 + v3 * h3 + b_out
    print(f"x = {xi} | target = {yi:.4f} | pred = {pred:.4f} | errore = {pred - yi:+.4f}")

```

---

### Confronto dei risultati

Aggiungendo i 3 neuroni nascosti ReLU, l'errore quadratico medio (MSE) crolla di quasi **100 volte** rispetto al neurone singolo (passando da $0{,}01082$ a $0{,}00013$):

| $x$ | Target $y$ | 1 Neurone ReLU ($\hat{y}$) | Errore (1 neurone) | 3 Neuroni ReLU ($\hat{y}$) | Errore (3 neuroni) |
| --- | --- | --- | --- | --- | --- |
| **0** | 0,0000 | 0,1954 | +0,1954 | 0,0000 | 0,0000 |
| **1** | 0,4518 | 0,3633 | −0,0885 | 0,4518 | 0,0000 |
| **2** | 0,6389 | 0,5311 | −0,1077 | 0,6562 | +0,0173 |
| **3** | 0,7825 | 0,6990 | −0,0834 | 0,7721 | −0,0104 |
| **4** | 0,9035 | 0,8669 | −0,0366 | 0,8880 | −0,0155 |
| **5** | 1,0102 | 1,0348 | +0,0247 | 1,0038 | −0,0063 |
| **6** | 1,1066 | 1,2027 | +0,0962 | 1,1197 | +0,0131 |

### Cosa hanno imparato i 3 neuroni?

Analizzando i parametri appresi si vede chiaramente la divisione dei compiti:

1. **Neurone 2** ($z_2 = -0{,}3167x + 0{,}3351$): resta attivo solo per $x < 1{,}06$ (quindi solo su $x=0$ e $x=1$) e crea la forte pendenza iniziale tra $x=0$ e $x=1$ (dove $y$ salta subito da $0$ a $0{,}4518$).
2. **Neurone 3** ($z_3 = -0{,}3477x + 0{,}5113$): resta attivo fino a $x \approx 1{,}47$, ammorbidendo la curva tra $x=1$ e $x=2$.
3. **Neurone 1** ($z_1 = 0{,}3256x + 0{,}1451$): resta sempre attivo su tutto l'intervallo $[0, 6]$ e fornisce la pendenza costante (circa $+0{,}116$ per ogni unità di $x$) con cui la curva prosegue da $x=2$ fino a $x=6$.

```python
import numpy as np

x = np.array([0, 1, 2, 3, 4, 5, 6], dtype=float)
y = np.array([0.0, 0.4517539514526256, 0.6388765649999398, 0.7824607964359516, 0.9035079029052512, 1.0101525445522108, 1.1065666703449761])

def train_relu_2(epochs=30000, lr=0.01):
    w1, b1 = 0.5, 0.0
    w2, b2 = -0.3, 0.45
    v1, v2, b_out = 0.5, -0.5, 0.0
    
    for ep in range(epochs):
        loss_tot = 0.0
        for i in range(len(x)):
            xi, yi = x[i], y[i]
            z1 = w1 * xi + b1
            h1 = z1 if z1 > 0 else 0.0
            
            z2 = w2 * xi + b2
            h2 = z2 if z2 > 0 else 0.0
            
            y_pred = v1 * h1 + v2 * h2 + b_out
            
            err = y_pred - yi
            loss_tot += 0.5 * err ** 2
            
            dL_dy = err
            dL_dv1 = dL_dy * h1
            dL_dv2 = dL_dy * h2
            dL_dbout = dL_dy
            
            dL_dz1 = (dL_dy * v1) if z1 > 0 else 0.0
            dL_dz2 = (dL_dy * v2) if z2 > 0 else 0.0
            
            dL_dw1, dL_db1 = dL_dz1 * xi, dL_dz1
            dL_dw2, dL_db2 = dL_dz2 * xi, dL_dz2
            
            v1 -= lr * dL_dv1
            v2 -= lr * dL_dv2
            b_out -= lr * dL_dbout
            
            w1 -= lr * dL_dw1
            b1 -= lr * dL_db1
            w2 -= lr * dL_dw2
            b2 -= lr * dL_db2
            
    mse = loss_tot * 2 / len(x)
    print(f"MSE: {mse:.8f}")
    print(f"w1={w1:.4f}, b1={b1:.4f}, v1={v1:.4f}")
    print(f"w2={w2:.4f}, b2={b2:.4f}, v2={v2:.4f}")
    print(f"b_out={b_out:.4f}")
    for xi, yi in zip(x, y):
        h1 = max(0.0, w1*xi + b1)
        h2 = max(0.0, w2*xi + b2)
        yp = v1*h1 + v2*h2 + b_out
        print(f"x={int(xi)}: target={yi:.4f}, pred={yp:.4f}, err={yp-yi:+.4f}")

train_relu_2()


```

```text
MSE: 0.00012957
w1=0.3254, b1=0.1458, v1=0.3560
w2=-0.4656, b2=0.5884, v2=-0.7214
b_out=0.3726
x=0: target=0.0000, pred=-0.0000, err=-0.0000
x=1: target=0.4518, pred=0.4518, err=-0.0000
x=2: target=0.6389, pred=0.6562, err=+0.0173
x=3: target=0.7825, pred=0.7721, err=-0.0104
x=4: target=0.9035, pred=0.8880, err=-0.0155
x=5: target=1.0102, pred=1.0038, err=-0.0063
x=6: target=1.1066, pred=1.1197, err=+0.0131


```

Con **2 neuroni nascosti ReLU** e un neurone lineare di uscita otteniamo esattamente la stessa precisione della rete a 3 neuroni ($\text{MSE} \approx 0{,}00013$), perché sui 7 punti discreti basta un unico "gomito" (cambio di pendenza) tra il tratto ripido iniziale ($x \in [0, 1]$) e quello più dolce successivo ($x \in [1, 6]$).

```text
                 ┌── h1 (ReLU) ──┐
x ───────────────┤               ├──► ŷ (lineare)
                 └── h2 (ReLU) ──┘

```

### Codice Python da zero (2 neuroni nascosti ReLU)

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

def relu(z):
    return z if z > 0 else 0.0

def relu_derivata(z):
    return 1.0 if z > 0 else 0.0

# Inizializzazione dei 2 neuroni nascosti
w1, b1 = 0.5, 0.0      # attivo su tutto l'intervallo [0, 6]
w2, b2 = -0.3, 0.45    # attivo solo nella parte iniziale (x < 1.5)

# Pesi dello strato di uscita
v1, v2 = 0.5, -0.5
b_out = 0.0

learning_rate = 0.01
epoche = 30000

for epoca in range(epoche):
    loss_totale = 0.0
    for i in range(len(x)):
        xi = x[i]
        yi = target[i]

        # 1. FORWARD
        z1 = w1 * xi + b1
        h1 = relu(z1)

        z2 = w2 * xi + b2
        h2 = relu(z2)

        y_pred = v1 * h1 + v2 * h2 + b_out

        # 2. LOSS
        errore = y_pred - yi
        loss_totale += 0.5 * errore ** 2

        # 3. BACKPROPAGATION
        dL_dy = errore

        # Gradienti strato di uscita
        dL_dv1 = dL_dy * h1
        dL_dv2 = dL_dy * h2
        dL_dbout = dL_dy

        # Propagazione attraverso le 2 ReLU nascoste
        dL_dz1 = (dL_dy * v1) * relu_derivata(z1)
        dL_dz2 = (dL_dy * v2) * relu_derivata(z2)

        # Gradienti strato nascosto
        dL_dw1, dL_db1 = dL_dz1 * xi, dL_dz1
        dL_dw2, dL_db2 = dL_dz2 * xi, dL_dz2

        # 4. AGGIORNAMENTO PARAMETRI
        v1 -= learning_rate * dL_dv1
        v2 -= learning_rate * dL_dv2
        b_out -= learning_rate * dL_dbout

        w1 -= learning_rate * dL_dw1
        b1 -= learning_rate * dL_db1
        w2 -= learning_rate * dL_dw2
        b2 -= learning_rate * dL_db2

print(f"MSE finale: {loss_totale * 2 / len(x):.8f}\n")
for xi, yi in zip(x, target):
    h1 = relu(w1 * xi + b1)
    h2 = relu(w2 * xi + b2)
    pred = v1 * h1 + v2 * h2 + b_out
    print(f"x = {xi} | target = {yi:.4f} | pred = {pred:.4f} | errore = {pred - yi:+.4f}")

```

---

### Risultati numerici

| $x$ | Target $y$ | Predizione 2 ReLU ($\hat{y}$) | Errore ($\hat{y} - y$) |
| --- | --- | --- | --- |
| **0** | 0,0000 | 0,0000 | 0,0000 |
| **1** | 0,4518 | 0,4518 | 0,0000 |
| **2** | 0,6389 | 0,6562 | +0,0173 |
| **3** | 0,7825 | 0,7721 | −0,0104 |
| **4** | 0,9035 | 0,8880 | −0,0155 |
| **5** | 1,0102 | 1,0038 | −0,0063 |
| **6** | 1,1066 | 1,1197 | +0,0131 |

### Come si dividono il lavoro i 2 neuroni?

* **Neurone 1** ($w_1 \approx 0{,}3254$, $b_1 \approx 0{,}1458$, peso d'uscita $v_1 \approx 0{,}3560$): resta attivo per tutti gli ingressi $x \ge 0$ e imposta la retta di base $\hat{y} \approx 0{,}1159x + 0{,}4245$, che approssima la parte superiore della curva da $x = 2$ a $x = 6$.
* **Neurone 2** ($w_2 \approx -0{,}4656$, $b_2 \approx 0{,}5884$, peso d'uscita $v_2 \approx -0{,}7214$): si spegne esattamente a $x = \frac{0{,}5884}{0{,}4656} \approx 1{,}26$. Per $x = 0$ e $x = 1$ è attivo e sottrae un contributo lineare che abbassa il punto iniziale a $y(0) = 0{,}0000$ e passa esattamente per $y(1) = 0{,}4518$, creando la spezzata a due segmenti.
