import math
import matplotlib.pyplot as plt


def bisection(f, a, b, eps=1e-9, max_iter=200):
    fa, fb = f(a), f(b)
    if fa * fb > 0:
        raise ValueError(f"Нет смены знака на [{a}, {b}]: f(a)={fa}, f(b)={fb}")
    journal = []
    for n in range(1, max_iter + 1):
        c = (a + b) / 2
        fc = f(c)
        length = b - a
        journal.append({
            "iter": n,
            "a": a,
            "b": b,
            "c": c,
            "f(c)": fc,
            "length": length,
        })
        if fc == 0:
            return c, journal, "f_zero"
        if length < eps:
            return c, journal, "ok"
        if fa * fc < 0:
            b = c
            fb = fc
        else:
            a = c
            fa = fc
    return c, journal, "max_iter"


def print_journal(journal, title=""):
    if title:
        print(f"\n=== {title} ===")
    print(f"{'n':>3} | {'a':>12} | {'b':>12} | {'c':>12} | "
          f"{'f(c)':>14} | {'b-a':>10}")
    print("-" * 80)
    for row in journal:
        print(f"{row['iter']:>3} | {row['a']:>12.6f} | {row['b']:>12.6f} | "
              f"{row['c']:>12.6f} | {row['f(c)']:>14.3e} | "
              f"{row['length']:>10.2e}")


def f(x, k):
    return math.cos(x) - k * x


a0, b0 = 0.0, 2.0

print("Задача 2. f(x) = cos(x) - k*x")
print(f"f(0) = {f(0, 0.5):.6f}, f(2) = {f(2, 0.5):.6f}")
print("Знаки разные, корень на [0, 2] есть.")

root05, journal, status = bisection(lambda x: f(x, 0.5), a0, b0, eps=1e-9)
print_journal(journal, "k = 0.5, [0, 2], eps = 1e-9")
print(f"корень: {root05:.12f}, статус: {status}, итераций: {len(journal)}, |f| = {abs(f(root05, 0.5)):.3e}")

print("\nk | корень | итерации | |f(корень)|")
rows = []
for k in (0.5, 1, 2, 5):
    root, journal, status = bisection(lambda x, k=k: f(x, k), a0, b0, eps=1e-9)
    rows.append((k, root, len(journal), abs(f(root, k)), status))
    print(f"{k:g} | {root:.12f} | {len(journal)} | {abs(f(root, k)):.3e}")

ks = []
roots = []
k = 0.1
while k <= 10 + 1e-9:
    root, _, _ = bisection(lambda x, k=k: f(x, k), a0, b0, eps=1e-9)
    ks.append(k)
    roots.append(root)
    k = round(k + 0.1, 10)

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(ks, roots, color="steelblue")
ax.set_xlabel("k")
ax.set_ylabel("корень")
ax.set_title("Корень cos(x) - kx = 0")
ax.grid(True, alpha=0.3)
plt.tight_layout()
fig.savefig("задача2_корень_от_k.png", dpi=150, bbox_inches="tight")
plt.close()

# эталон для ошибки: тот же отрезок, но eps гораздо меньше 1e-12
x_star, _, _ = bisection(lambda x: f(x, 0.5), a0, b0, eps=1e-15)

print("\neps | итерации | |x - x*| | log2(длина/eps)")
eps_list = [1e-3, 1e-6, 1e-9, 1e-12]
iters = []
for eps in eps_list:
    root, journal, status = bisection(lambda x: f(x, 0.5), a0, b0, eps=eps)
    err = abs(root - x_star)
    theory = math.log2((b0 - a0) / eps)
    iters.append(len(journal))
    print(f"{eps:.0e} | {len(journal)} | {err:.3e} | {theory:.2f} | {status}")

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot([3, 6, 9, 12], iters, "o-", color="steelblue", label="бисекция")
theory_n = [math.log2((b0 - a0) / eps) for eps in eps_list]
ax.plot([3, 6, 9, 12], theory_n, "s--", color="gray", label="log2(длина/eps)")
ax.set_xlabel("−log10(ε)")
ax.set_ylabel("число итераций")
ax.set_title("Итерации при разной точности, k = 0.5")
ax.grid(True, alpha=0.3)
ax.legend()
plt.tight_layout()
fig.savefig("задача2_итерации_от_eps.png", dpi=150, bbox_inches="tight")
plt.close()

print("\nk = 0, уравнение cos(x) = 0")
print(f"f(0) = {f(0, 0):.6f}, f(2) = {f(2, 0):.6f}")
try:
    root0, journal0, status0 = bisection(lambda x: f(x, 0), a0, b0, eps=1e-9)
    print(f"бисекция на [0, 2] работает: корень {root0:.12f}, статус {status0}, итераций {len(journal0)}")
    print(f"π/2 = {math.pi / 2:.12f}, |x - π/2| = {abs(root0 - math.pi / 2):.3e}")
except ValueError as err:
    print("бисекция не запустилась:", err)

print(f"\nкорень при k=0.1: {roots[0]:.6f}")
print(f"корень при k=10: {roots[-1]:.6f}")
print(f"π/2 = {math.pi / 2:.6f}")
