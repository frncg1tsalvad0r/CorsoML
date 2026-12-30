```python
import numpy as np
import matplotlib.pyplot as plt

# Dato singolo: input x = 2, target y = 6
# Modello: y_hat = w * x  (1 neurone, senza bias, senza funzione di attivazione)
# Errore (Loss): L = (y_hat - y)^2

x = 2.0
y = 6.0
lr = 0.05  # learning rate
w = 0.0    # peso iniziale

w_history = [w]
loss_history = [(w * x - y) ** 2]

print("Iter |    w   |  y_hat |  Loss  |  Grad (dL/dw) |  Nuovo w")
print("-" * 58)
for i in range(1, 7):
    y_hat = w * x
    loss = (y_hat - y) ** 2
    # Backpropagation (chain rule):
    # dL/dw = dL/dy_hat * dy_hat/dw = 2*(y_hat - y) * x
    grad = 2 * (y_hat - y) * x
    w_new = w - lr * grad
    print(f"  {i}  | {w:6.3f} | {y_hat:6.3f} | {loss:6.3f} | {grad:13.3f} | {w_new:8.3f}")
    w = w_new
    w_history.append(w)
    loss_history.append((w * x - y) ** 2)

# Grafico della parabola della Loss e dei passi della discesa del gradiente
w_vals = np.linspace(-0.5, 6.5, 200)
loss_vals = (w_vals * x - y) ** 2

plt.figure(figsize=(7, 4.5))
plt.plot(w_vals, loss_vals, label=r'$Loss = (w \cdot x - y)^2$', color='#1f77b4', linewidth=2)
plt.plot(w_history, loss_history, 'o-', color='#d62728', markersize=7, linewidth=1.5, label='Passi del gradiente discendente')

# Etichette solo per i primi passi per non affollare
for idx in range(4):
    plt.annotate(f"Step {idx}\nw={w_history[idx]:.2f}",
                 (w_history[idx], loss_history[idx]),
                 textcoords="offset points", xytext=(10, 8), fontsize=8.5, color='#333333')

plt.axvline(3.0, color='green', linestyle='--', alpha=0.6, label='Minimo ottimo (w = 3)')
plt.title('Gradiente Discendente su 1 Neurone ($x=2, y=6, \\eta=0.05$)')
plt.xlabel('Peso $w$')
plt.ylabel('Errore (Loss) $L$')
plt.legend()
plt.grid(True, linestyle=':', alpha=0.6)
plt.tight_layout()
plt.savefig('gradiente_discendente.png', dpi=150)
print("Grafico salvato come gradiente_discendente.png")


```

```text
Iter |    w   |  y_hat |  Loss  |  Grad (dL/dw) |  Nuovo w
----------------------------------------------------------
  1  |  0.000 |  0.000 | 36.000 |       -24.000 |    1.200
  2  |  1.200 |  2.400 | 12.960 |       -14.400 |    1.920
  3  |  1.920 |  3.840 |  4.666 |        -8.640 |    2.352
  4  |  2.352 |  4.704 |  1.680 |        -5.184 |    2.611
  5  |  2.611 |  5.222 |  0.605 |        -3.110 |    2.767
  6  |  2.767 |  5.533 |  0.218 |        -1.866 |    2.860
Grafico salvato come gradiente_discendente.png


```

L'idea è questa: hai un modello con un peso $w$, fai una previsione, misuri quanto è sbagliata (**Loss**) e usi la **derivata (gradiente)** per capire in che direzione spostare $w$ per ridurre l'errore.

---

### 1. Il setup minimo (1 neurone, nessuna attivazione)

* **Dato di esempio:** input $x = 2$, valore vero $y = 6$ (quindi vogliamo imparare che $w = 3$).
* **Previsione (Forward):** $\hat{y} = w \cdot x$
* **Errore (Loss):** $L = (\hat{y} - y)^2$
* **Learning rate:** $\eta = 0.05$ (quanto è grande il passo)

---

### 2. Backpropagation (1 sola formula)

Per sapere come cambiare $w$, calcoliamo la derivata dell'errore rispetto a $w$ usando la regola della catena:

$$\frac{\partial L}{\partial w} = \underbrace{\frac{\partial L}{\partial \hat{y}}}_{2(\hat{y} - y)} \cdot \underbrace{\frac{\partial \hat{y}}{\partial w}}_{x} = 2(\hat{y} - y) \cdot x$$

Poi aggiorniamo il peso nella direzione **opposta** al gradiente (per scendere lungo la curva):

$$w_{\text{nuovo}} = w - \eta \cdot \frac{\partial L}{\partial w}$$

---

### 3. Esempio numerico (partendo da $w = 0$)

| Step | $w$ | Previsione $\hat{y} = 2w$ | Loss $(\hat{y}-6)^2$ | Gradiente $\frac{\partial L}{\partial w}$ | Nuovo $w$ |
| --- | --- | --- | --- | --- | --- |
| **1** | 0.00 | 0.00 | 36.00 | -24.00 | **1.20** |
| **2** | 1.20 | 2.40 | 12.96 | -14.40 | **1.92** |
| **3** | 1.92 | 3.84 | 4.67 | -8.64 | **2.35** |
| **4** | 2.35 | 4.70 | 1.68 | -5.18 | **2.61** |

*Nota:* il gradiente è negativo (la curva scende verso destra), quindi sottraendolo ($w - \eta \cdot (-24)$) il peso **aumenta** verso il minimo ottimo $w = 3$. Man mano che ci avviciniamo al fondo, la pendenza diminuisce e i passi diventano più piccoli.

---

### 4. Codice Python (minimo indispensabile) con Matplotlib

```python
import numpy as np
import matplotlib.pyplot as plt

x, y, lr, w = 2.0, 6.0, 0.05, 0.0
w_hist, loss_hist = [w], [(w * x - y) ** 2]

for _ in range(6):
    y_hat = w * x
    grad = 2 * (y_hat - y) * x        # Backpropagation
    w = w - lr * grad                 # Gradiente discendente
    w_hist.append(w)
    loss_hist.append((w * x - y) ** 2)

# Grafico
w_vals = np.linspace(-0.5, 6.5, 200)
plt.plot(w_vals, (w_vals * x - y) ** 2, label=r'$Loss = (wx - y)^2$')
plt.plot(w_hist, loss_hist, 'ro-', label='Passi discesa del gradiente')
plt.axvline(3.0, color='green', linestyle='--', label='Minimo ottimo (w = 3)')
plt.xlabel('Peso w')
plt.ylabel('Errore (Loss)')
plt.legend()
plt.grid(True, linestyle=':')
plt.show()

```
