import math
import matplotlib.pyplot as plt
import numpy as np


def bisection(f, a, b, eps=1e-9, max_iter=200):
    fa, fb = f(a), f(b)
    if fa * fb > 0:
        raise ValueError(f"Нет смены знака на [{a}, {b}]: f(a)={fa}, f(b)={fb}")
    journal = []
    for k in range(1, max_iter + 1):
        c = (a + b) / 2
        fc = f(c)
        length = b - a
        journal.append({
            "iter": k,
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
    print(f"{'k':>3} | {'a':>12} | {'b':>12} | {'c':>12} | "
          f"{'f(c)':>14} | {'b-a':>10}")
    print("-" * 80)
    for row in journal:
        print(f"{row['iter']:>3} | {row['a']:>12.6f} | {row['b']:>12.6f} | "
              f"{row['c']:>12.6f} | {row['f(c)']:>14.3e} | "
              f"{row['length']:>10.2e}")


def f1(x):
    return x**3 - 6 * x**2 + 11 * x - 6


intervals = [
    (0.55, 1.05, 1),
    (1.45, 2.35, 2),
    (2.20, 3.90, 3),
]

xs = np.linspace(0, 4, 400)
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(xs, f1(xs), color="steelblue", label="f(x)")
ax.axhline(0, color="black", lw=0.8)
for a, b, exact in intervals:
    ax.axvspan(a, b, alpha=0.15)
    ax.plot(exact, 0, "o", color="crimson")
ax.set_xlabel("x")
ax.set_ylabel("f(x)")
ax.set_title("f(x) = x³ − 6x² + 11x − 6 на [0, 4]")
ax.grid(True, alpha=0.3)
ax.legend()
plt.tight_layout()
fig.savefig("задача1_полином.png", dpi=150, bbox_inches="tight")
plt.close()
print("График: задача1_полином.png")

print("\nкорень | итерации | длина | log2(длина/eps) | Δ | δ")
for a, b, exact in intervals:
    root, journal, status = bisection(f1, a, b, eps=1e-9)
    print_journal(journal, f"корень около {exact}, интервал [{a}, {b}]")
    abs_err = abs(root - exact)
    rel_err = abs_err / abs(exact)
    theory = math.log2((b - a) / 1e-9)
    print(f"корень: {root:.12f}, статус: {status}, итераций: {len(journal)}")
    print(f"{exact} | {len(journal)} | {b - a:.2f} | {theory:.2f} | {abs_err:.3e} | {rel_err:.3e}")
