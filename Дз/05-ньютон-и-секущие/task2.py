import math
import matplotlib.pyplot as plt
import numpy as np


def newton(f, df, x0, eps=1e-12, max_iter=100):
    journal = []
    x = x0
    for k in range(1, max_iter + 1):
        fx = f(x)
        dfx = df(x)
        if dfx == 0:
            return x, journal, "zero_derivative"
        x_new = x - fx / dfx
        journal.append({
            "iter": k,
            "x": x,
            "f(x)": fx,
            "step": abs(x_new - x),
        })
        if abs(x_new - x) < eps or abs(fx) < eps:
            return x_new, journal, "ok"
        x = x_new
    return x, journal, "max_iter"


def secant(f, x0, x1, eps=1e-12, max_iter=100):
    journal = []
    x_prev, x_curr = x0, x1
    f_prev, f_curr = f(x_prev), f(x_curr)
    for k in range(1, max_iter + 1):
        if f_curr - f_prev == 0:
            return x_curr, journal, "zero_denominator"
        x_new = x_curr - f_curr * (x_curr - x_prev) / (f_curr - f_prev)
        journal.append({
            "iter": k,
            "x_new": x_new,
            "f_curr": f_curr,
            "step": abs(x_new - x_curr),
            "den": f_curr - f_prev,
        })
        if abs(x_new - x_curr) < eps or abs(f_curr) < eps:
            return x_new, journal, "ok"
        x_prev, f_prev = x_curr, f_curr
        x_curr = x_new
        f_curr = f(x_curr)
    return x_curr, journal, "max_iter"


def bisection(f, a, b, eps=1e-12, max_iter=200):
    fa, fb = f(a), f(b)
    if fa * fb > 0:
        raise ValueError(f"Нет смены знака на [{a}, {b}]: f(a)={fa}, f(b)={fb}")
    for k in range(1, max_iter + 1):
        c = (a + b) / 2
        fc = f(c)
        length = b - a
        if fc == 0 or length < eps:
            return c, k, "ok"
        if fa * fc < 0:
            b = c
        else:
            a = c
            fa = fc
    return c, k, "max_iter"


def f(x, k):
    return math.exp(x) - k * x


def df(x, k):
    return math.exp(x) - k


def right_end(k):
    b = math.log(k) + 1
    while f(b, k) <= 0:
        b += 1
    return b


print("Задача 2. f(x) = exp(x) - k*x")

k = 1
x_min = math.log(k)
print(f"k = 1: минимум в x = {x_min:.1f}, f(min) = {f(x_min, k):.4f}")
print("Минимум больше нуля, график не пересекает ось. Действительных корней нет.")

k = math.e
print(f"k = e: f(1) = {f(1, k):.3e}, f'(1) = {df(1, k):.3e}")
root_n, _, st_n = newton(lambda x: f(x, k), lambda x: df(x, k), 1.0)
print(f"Ньютон с x0 = 1: статус {st_n}, x = {root_n}")
root_s, j_s, st_s = secant(lambda x: f(x, k), 0.5, 1.5, max_iter=15)
print(f"Секущие с 0.5 и 1.5: статус {st_s}, итераций {len(j_s)}, последнее x = {root_s:.6f}")
print(f"первый шаг уводит в x = {j_s[0]['x_new']:.3f}, знаменатель {j_s[-1]['den']:.3e}")
try:
    bisection(lambda x: f(x, k), 0, 2)
    print("Бисекция на [0, 2] запустилась")
except ValueError as err:
    print("Бисекция на [0, 2]:", err)
print("В точке x = 1 график только касается оси: и значение, и производная равны нулю. Ньютон делит на f', поэтому сразу останавливается. У секущих хорда почти горизонтальна, знаменатель стремится к нулю, первый шаг улетает. Бисекция ищет смену знака, а f(x) >= 0 на всём отрезке, смены нет.")

starts = {
    3: {
        "меньший": (0.5, 0.0, 0.8, 0.0, 1.0),
        "больший": (2.0, 1.0, 2.0, 1.0, 2.0),
    },
    5: {
        "меньший": (0.2, 0.0, 0.4, 0.0, 0.5),
        "больший": (3.0, 2.0, 4.0, 2.0, 4.0),
    },
}

for k, sides in starts.items():
    print(f"\nk = {k}")
    print("метод | какой | корень | итерации | статус")
    for name, (x0, s0, s1, a, b) in sides.items():
        rn, jn, sn = newton(lambda x, k=k: f(x, k), lambda x, k=k: df(x, k), x0)
        rs, js, ss = secant(lambda x, k=k: f(x, k), s0, s1)
        rb, nb, sb = bisection(lambda x, k=k: f(x, k), a, b)
        print(f"Ньютон | {name} | {rn:.12f} | {len(jn)} | {sn}")
        print(f"Секущие | {name} | {rs:.12f} | {len(js)} | {ss}")
        print(f"Бисекция | {name} | {rb:.12f} | {nb} | {sb}")

ks = [math.e]
lefts = [1.0]
rights = [1.0]
k = round(math.e + 0.1, 10)
while k <= 10 + 1e-9:
    left, _, _ = bisection(lambda x, k=k: f(x, k), 0.0, math.log(k))
    right, _, _ = bisection(lambda x, k=k: f(x, k), math.log(k), right_end(k))
    ks.append(k)
    lefts.append(left)
    rights.append(right)
    k = round(k + 0.1, 10)
if ks[-1] < 10:
    left, _, _ = bisection(lambda x: f(x, 10), 0.0, math.log(10))
    right, _, _ = bisection(lambda x: f(x, 10), math.log(10), right_end(10))
    ks.append(10.0)
    lefts.append(left)
    rights.append(right)

fig, ax = plt.subplots(figsize=(8, 5))
xs = np.linspace(-1, 4, 400)
for k, color in ((1, "gray"), (math.e, "steelblue"), (3, "crimson")):
    label = "k = e" if abs(k - math.e) < 1e-12 else f"k = {k:g}"
    ax.plot(xs, [f(x, k) for x in xs], color=color, label=label)
ax.axhline(0, color="black", lw=0.8)
ax.set_ylim(-2, 4)
ax.set_xlabel("x")
ax.set_ylabel("f(x)")
ax.set_title("exp(x) - kx")
ax.grid(True, alpha=0.3)
ax.legend()
plt.tight_layout()
fig.savefig("task2_функции.png", dpi=150, bbox_inches="tight")
plt.close()

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(ks, lefts, color="steelblue", label="меньший корень")
ax.plot(ks, rights, color="crimson", label="больший корень")
ax.set_xlabel("k")
ax.set_ylabel("корень")
ax.set_title("Корни exp(x) - kx = 0")
ax.grid(True, alpha=0.3)
ax.legend()
plt.tight_layout()
fig.savefig("task2_корни.png", dpi=150, bbox_inches="tight")
plt.close()

print(f"\nпри k = e оба корня в точке 1")
print(f"сразу после e: {lefts[1]:.4f} и {rights[1]:.4f}")
print(f"при k = {ks[-1]:.1f}: {lefts[-1]:.4f} и {rights[-1]:.4f}")
print("Когда k чуть больше e, два корня только расходятся от 1. Когда k растёт дальше, меньший корень идёт к 0, больший уходит вправо. Число итераций от k почти не меняется: Ньютон несколько шагов, секущие чуть больше, бисекция около 40. Параметр меняет, сколько корней и где они, а скорость задаёт метод.")
print("Графики: task2_функции.png, task2_корни.png")
