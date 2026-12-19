import math
import matplotlib.pyplot as plt
import numpy as np


def newton(f, df, x0, eps=1e-12, max_iter=100):
    journal = []
    x = x0
    for k in range(1, max_iter + 1):
        fx = f(x)
        dfx = df(x)
        if dfx == 0 or abs(dfx) < 1e-14:
            return x, journal, "zero_derivative"
        x_new = x - fx / dfx
        journal.append({
            "iter": k,
            "x": x,
            "f(x)": fx,
            "f'(x)": dfx,
            "x_new": x_new,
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
            "x_prev": x_prev,
            "x_curr": x_curr,
            "f_curr": f_curr,
            "x_new": x_new,
            "step": abs(x_new - x_curr),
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
    journal = []
    for k in range(1, max_iter + 1):
        c = (a + b) / 2
        fc = f(c)
        length = b - a
        journal.append({"iter": k, "c": c, "f(c)": fc, "length": length})
        if fc == 0 or length < eps:
            return c, journal, "ok"
        if fa * fc < 0:
            b = c
        else:
            a = c
            fa = fc
    return c, journal, "max_iter"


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
print(f"\nk = 1: минимум в x = ln(1) = {x_min:.1f}, f(min) = {f(x_min, k):.4f}")
print("Минимум больше нуля, график не пересекает ось. Корней нет.")

k = math.e
print(f"\nk = e: f(1) = {f(1, k):.3e}, f'(1) = {df(1, k):.3e}")
root_n, j_n, st_n = newton(lambda x: f(x, k), lambda x: df(x, k), x0=1.0)
print(f"Ньютон с x0 = 1: статус {st_n}, x = {root_n}")
root_s, j_s, st_s = secant(lambda x: f(x, k), 0.5, 1.5, max_iter=15)
print(f"Секущие с 0.5 и 1.5: статус {st_s}, итераций {len(j_s)}, последнее x = {root_s:.6f}")
if j_s:
    print(f"  первый шаг уводит в x = {j_s[0]['x_new']:.3f}")
    print(f"  через 15 шагов всё ещё x = {j_s[-1]['x_new']:.6f}, шаг {j_s[-1]['step']:.3e}")
    print("  у точки касания f почти не меняется, знаменатель секущей стремится к нулю")
try:
    bisection(lambda x: f(x, k), 0, 2, eps=1e-12)
    print("Бисекция на [0, 2] запустилась")
except ValueError as err:
    print("Бисекция на [0, 2]:", err)

cases = {
    3: {
        "left": (0.5, (0.0, 0.8), (0.0, 1.0)),
        "right": (2.0, (1.0, 2.0), (1.0, 2.0)),
    },
    5: {
        "left": (0.2, (0.0, 0.4), (0.0, 0.5)),
        "right": (3.0, (2.0, 4.0), (2.0, 4.0)),
    },
}

for k, sides in cases.items():
    print(f"\nk = {k}")
    print("метод | корень | итерации | статус")
    for name, (x0, (s0, s1), (a, b)) in sides.items():
        rn, jn, sn = newton(lambda x, k=k: f(x, k), lambda x, k=k: df(x, k), x0)
        rs, js, ss = secant(lambda x, k=k: f(x, k), s0, s1)
        rb, jb, sb = bisection(lambda x, k=k: f(x, k), a, b)
        print(f"Ньютон {name} | {rn:.12f} | {len(jn)} | {sn} | старт {x0}")
        print(f"Секущие {name} | {rs:.12f} | {len(js)} | {ss} | старт {s0}, {s1}")
        print(f"Бисекция {name} | {rb:.12f} | {len(jb)} | {sb} | отрезок [{a}, {b}]")

ks = [math.e]
lefts = [1.0]
rights = [1.0]
k = math.e + 0.1
while k <= 10 + 1e-9:
    a_right = right_end(k)
    rb, _, _ = bisection(lambda x, k=k: f(x, k), math.log(k), a_right)
    lb, _, _ = bisection(lambda x, k=k: f(x, k), 0.0, math.log(k))
    ks.append(k)
    lefts.append(lb)
    rights.append(rb)
    k = round(k + 0.1, 10)

fig, ax = plt.subplots(figsize=(8, 5))
xs = np.linspace(-1, 4, 400)
for k, color in ((1, "gray"), (math.e, "steelblue"), (3, "crimson")):
    label = "k = e" if abs(k - math.e) < 1e-12 else f"k = {k:g}"
    ax.plot(xs, [f(x, k) for x in xs], color=color, label=label)
ax.axhline(0, color="black", lw=0.8)
ax.set_ylim(-2, 4)
ax.set_xlabel("x")
ax.set_ylabel("f(x)")
ax.set_title("exp(x) - kx при k = 1, e, 3")
ax.grid(True, alpha=0.3)
ax.legend()
plt.tight_layout()
fig.savefig("задача9_2_функции.png", dpi=150, bbox_inches="tight")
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
fig.savefig("задача9_2_корни_от_k.png", dpi=150, bbox_inches="tight")
plt.close()

print(f"\nпри k = e оба корня в точке 1")
print(f"при k ≈ {ks[1]:.3f}: {lefts[1]:.4f} и {rights[1]:.4f}")
print(f"при k = {ks[-1]:.1f}: {lefts[-1]:.4f} и {rights[-1]:.4f}")
print("Графики: задача9_2_функции.png, задача9_2_корни_от_k.png")
