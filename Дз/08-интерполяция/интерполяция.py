import numpy as np
import matplotlib.pyplot as plt


def linear_interp(x_nodes, y_nodes, x):
    for i in range(len(x_nodes) - 1):
        if x_nodes[i] <= x <= x_nodes[i + 1]:
            t = (x - x_nodes[i]) / (x_nodes[i + 1] - x_nodes[i])
            return y_nodes[i] + t * (y_nodes[i + 1] - y_nodes[i])
    raise ValueError(f"x={x} вне диапазона [{x_nodes[0]}, {x_nodes[-1]}]")


def lagrange(x_nodes, y_nodes, x):
    n = len(x_nodes)
    result = 0.0
    for i in range(n):
        L_i = 1.0
        for j in range(n):
            if i != j:
                L_i *= (x - x_nodes[j]) / (x_nodes[i] - x_nodes[j])
        result += y_nodes[i] * L_i
    return result


print("Задача 1")
x_table = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
y_table = np.array([1.0, 2.718, 7.389, 20.086, 54.598])
x_test = np.array([0.5, 1.5, 2.5, 3.5])

print(f"{'x':>4} | {'exp':>10} | {'линейно':>10} | {'ошибка':>10} | {'Лагранж':>10} | {'ошибка':>10}")
for x in x_test:
    true_val = np.exp(x)
    lin = linear_interp(x_table, y_table, x)
    lag = lagrange(x_table, y_table, x)
    print(f"{x:4.1f} | {true_val:10.4f} | {lin:10.4f} | {abs(lin - true_val):10.4f} | "
          f"{lag:10.4f} | {abs(lag - true_val):10.4e}")

x_dense = np.linspace(0, 4, 300)
y_linear = np.array([linear_interp(x_table, y_table, x) for x in x_dense])
y_lagrange = np.array([lagrange(x_table, y_table, x) for x in x_dense])

plt.figure(figsize=(8, 5))
plt.plot(x_dense, np.exp(x_dense), "k--", lw=1, label="exp(x)")
plt.plot(x_dense, y_linear, "b-", lw=2, label="линейная")
plt.plot(x_dense, y_lagrange, "r-", lw=1.5, label="Лагранж")
plt.plot(x_table, y_table, "ko", markersize=8, label="узлы")
plt.grid(True, alpha=0.3)
plt.legend()
plt.title("Интерполяция e^x")
plt.xlabel("x")
plt.ylabel("y")
plt.tight_layout()
plt.savefig("задача1_exp.png", dpi=150, bbox_inches="tight")
plt.close()

print("\nЗадача 2")
def f_runge(x):
    return 1.0 / (1.0 + 25.0 * x**2)

ns = [4, 8, 12, 16]
x_dense = np.linspace(-1, 1, 500)
y_true = f_runge(x_dense)

fig, axes = plt.subplots(2, 2, figsize=(11, 8))
print(f"{'n':>4} | {'узлов':>6} | {'макс. ошибка':>14}")
for ax, n in zip(axes.ravel(), ns):
    x_nodes = np.linspace(-1, 1, n + 1)
    y_nodes = f_runge(x_nodes)
    y_poly = np.array([lagrange(x_nodes, y_nodes, x) for x in x_dense])
    err = np.max(np.abs(y_poly - y_true))
    print(f"{n:4d} | {n + 1:6d} | {err:14.4f}")
    ax.plot(x_dense, y_true, "k--", lw=1, label="f(x)")
    ax.plot(x_dense, y_poly, "r-", lw=1.2, label="Лагранж")
    ax.plot(x_nodes, y_nodes, "ko", ms=4, label="узлы")
    ax.set_title(f"n = {n}, узлов {n + 1}")
    ax.set_ylim(-1.5, 1.5)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
plt.tight_layout()
fig.savefig("задача2_рунге.png", dpi=150, bbox_inches="tight")
plt.close()
