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
        journal.append({"iter": k, "a": a, "b": b, "c": c, "f(c)": fc, "length": length})
        if fc == 0 or length < eps:
            return c, journal, "ok"
        if fa * fc < 0:
            b = c
        else:
            a = c
            fa = fc
    return c, journal, "max_iter"


def print_newton(journal, title=""):
    if title:
        print(f"\n=== {title} ===")
    print(f"{'k':>3} | {'x':>14} | {'f(x)':>14} | {'df(x)':>14} | {'шаг':>10}")
    print("-" * 70)
    for row in journal:
        print(f"{row['iter']:>3} | {row['x']:>14.10f} | {row['f(x)']:>14.3e} | "
              f"{row['f\'(x)']:>14.3e} | {row['step']:>10.2e}")


def print_secant(journal, title=""):
    if title:
        print(f"\n=== {title} ===")
    print(f"{'k':>3} | {'x_prev':>14} | {'x_curr':>14} | {'f_curr':>14} | {'шаг':>10}")
    print("-" * 70)
    for row in journal:
        print(f"{row['iter']:>3} | {row['x_prev']:>14.10f} | {row['x_curr']:>14.10f} | "
              f"{row['f_curr']:>14.3e} | {row['step']:>10.2e}")


def print_bisection(journal, title=""):
    if title:
        print(f"\n=== {title} ===")
    print(f"{'k':>3} | {'a':>12} | {'b':>12} | {'c':>12} | {'f(c)':>14} | {'b-a':>10}")
    print("-" * 80)
    for row in journal:
        print(f"{row['iter']:>3} | {row['a']:>12.6f} | {row['b']:>12.6f} | "
              f"{row['c']:>12.6f} | {row['f(c)']:>14.3e} | {row['length']:>10.2e}")


def f(x):
    return x**3 - 2 * x + 2


def df(x):
    return 3 * x**2 - 2


xs = np.linspace(-3, 3, 400)
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(xs, f(xs), color="steelblue")
ax.axhline(0, color="black", lw=0.8)
ax.axvline(0, color="black", lw=0.5)
ax.set_xlabel("x")
ax.set_ylabel("f(x)")
ax.set_title("f(x) = x^3 - 2x + 2")
ax.grid(True, alpha=0.3)
plt.tight_layout()
fig.savefig("task1_график.png", dpi=150, bbox_inches="tight")
plt.close()

xm = math.sqrt(2 / 3)
print("Задача 1. f(x) = x^3 - 2x + 2")
print(f"локальный максимум f({-xm:.4f}) = {f(-xm):.4f}")
print(f"локальный минимум f({xm:.4f}) = {f(xm):.4f}")
print("Минимум выше нуля, в минус график уходит только слева. На [-3, 3] корень один.")

root_bad, j_bad, st_bad = newton(f, df, 0.0, max_iter=8)
print_newton(j_bad, "Ньютон, x0 = 0")
print("статус:", st_bad)

root_n, j_n, st_n = newton(f, df, -2.0)
print_newton(j_n, "Ньютон, x0 = -2")
print(f"корень {root_n:.12f}, итераций {len(j_n)}, статус {st_n}")

root_s, j_s, st_s = secant(f, -2.0, -1.0)
print_secant(j_s, "Секущие, x0 = -2, x1 = -1")
print(f"корень {root_s:.12f}, итераций {len(j_s)}, статус {st_s}")

root_b, j_b, st_b = bisection(f, -2.0, -1.0)
print_bisection(j_b, "Бисекция, [-2, -1]")
print(f"корень {root_b:.12f}, итераций {len(j_b)}, статус {st_b}")

print("\nметод | старт | корень | итерации")
print(f"Ньютон | 0 | цикл 0 и 1 | {len(j_bad)}")
print(f"Ньютон | -2 | {root_n:.12f} | {len(j_n)}")
print(f"Секущие | -2, -1 | {root_s:.12f} | {len(j_s)}")
print(f"Бисекция | [-2, -1] | {root_b:.12f} | {len(j_b)}")
print("При x0 = 0 метод не упирается в нулевую производную: f'(0) = -2, f'(1) = 1. Касательная в 0 пересекает ось в 1, касательная в 1 пересекает ось в 0, и точки чередуются. Шаг каждый раз равен 1. Со старта -2, рядом с корнем, Ньютон сходится за несколько шагов. Секущим нужно больше, бисекции ещё больше: от старта зависит, сойдётся быстрый метод или нет.")
print("График: task1_график.png")
