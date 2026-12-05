import matplotlib.pyplot as plt
import numpy as np


def jacobi(A, b, eps, max_iter, x0=None):
    x = np.zeros(len(b)) if x0 is None else np.array(x0, dtype=float)
    diag = np.diag(A).astype(float)
    rest = A.astype(float).copy()
    np.fill_diagonal(rest, 0.0)
    journal = []
    status = "max_iter"
    for k in range(1, max_iter + 1):
        x_new = (b - rest @ x) / diag
        step = np.max(np.abs(x_new - x))
        res = np.max(np.abs(A @ x_new - b))
        journal.append((k, res, step))
        x = x_new
        if not np.isfinite(step) or not np.isfinite(res):
            status = "diverged"
            break
        if step < eps:
            status = "ok"
            break
    return x, journal, status


def row_gap(A):
    rows = []
    for i in range(A.shape[0]):
        diag = abs(A[i, i])
        others = np.sum(np.abs(A[i])) - diag
        rows.append((diag, others, diag > others))
    return rows


def poisson(n):
    h = 1.0 / (n + 1)
    A = np.zeros((n, n))
    for i in range(n):
        A[i, i] = 2.0 / h**2
        if i > 0:
            A[i, i - 1] = -1.0 / h**2
        if i < n - 1:
            A[i, i + 1] = -1.0 / h**2
    b = np.ones(n)
    return A, b, h


def rho_jacobi(A):
    diag = np.diag(A)
    off = A - np.diag(diag)
    return np.max(np.abs(np.linalg.eigvals(-off / diag[:, None])))


print("Задача 1")
results = []
journals = {}
solutions = {}
for n in (20, 50):
    A, b, h = poisson(n)
    gaps = row_gap(A)
    strict = sum(1 for _, _, ok in gaps if ok)
    print(f"n={n}, размер {A.shape}, ненулевых вне 3 диагоналей:",
          np.count_nonzero(A) - np.count_nonzero(np.diag(A)) - np.count_nonzero(np.diag(A, 1)) - np.count_nonzero(np.diag(A, -1)))
    print(f"строгое преобладание в {strict} строках из {n}, в остальных |диагональ| = сумме соседей")
    print(f"rho = {rho_jacobi(A):.6f}")
    x, journal, status = jacobi(A, b, eps=1e-8, max_iter=200_000)
    xs = np.arange(1, n + 1) * h
    exact = xs * (1.0 - xs) / 2.0
    err = np.max(np.abs(x - exact))
    print(f"итераций {len(journal)}, статус {status}, max |u - u_точн| = {err:.3e}")
    results.append((n, len(journal), err, status))
    journals[n] = journal
    solutions[n] = (xs, exact, x)

fig, axes = plt.subplots(2, 2, figsize=(11, 8))
for col, n in enumerate((20, 50)):
    xs, exact, got = solutions[n]
    axes[0, col].plot(xs, exact, color="gray", label="точное")
    axes[0, col].plot(xs, got, "o", ms=3, color="crimson", label="Якоби")
    axes[0, col].set_title(f"решение, n = {n}")
    axes[0, col].set_xlabel("x")
    axes[0, col].grid(True, alpha=0.3)
    axes[0, col].legend()
    ks = [row[0] for row in journals[n]]
    res = [row[1] for row in journals[n]]
    axes[1, col].semilogy(ks, res, color="steelblue")
    axes[1, col].set_title(f"невязка, n = {n}")
    axes[1, col].set_xlabel("итерация")
    axes[1, col].grid(True, which="both", alpha=0.3)
plt.tight_layout()
fig.savefig("task1_якоби.png", dpi=150, bbox_inches="tight")
plt.close()
print("n | итерации | max ошибка | статус")
for n, k, err, status in results:
    print(f"{n} | {k} | {err:.3e} | {status}")
print("График: task1_якоби.png")

print("\nЗадача 2")
A = np.array([
    [1, 2, -3, 1],
    [4, -1, 1, 2],
    [2, 3, 1, -1],
    [1, -2, 3, 5],
], dtype=float)
b = np.array([5, 0, 10, 3], dtype=float)

def show_dom(title, M):
    print(title)
    for i, (diag, others, ok) in enumerate(row_gap(M), start=1):
        print(f"строка {i}: |a_ii|={diag:.0f}, сумма остальных={others:.0f}, доминирует={ok}")

show_dom("до перестановки", A)
x, j1, st1 = jacobi(A, b, eps=1e-10, max_iter=500)
print(f"как есть: итераций {len(j1)}, статус {st1}, последняя невязка {j1[-1][1]}")

order = [1, 0, 3, 2]
A2 = A[order]
b2 = b[order]
show_dom("после перестановки строк 1↔2 и 3↔4", A2)
x2, j2, st2 = jacobi(A2, b2, eps=1e-10, max_iter=500)
print(f"после перестановки: итераций {len(j2)}, статус {st2}, последняя невязка {j2[-1][1]}")

print("x0 | итераций до невязки > 1 | статус на 500")
starts = {
    "нули": np.zeros(4),
    "единицы": np.ones(4),
    "случайный": np.random.default_rng(0).normal(size=4),
}
for name, x0 in starts.items():
    _, journal, status = jacobi(A2, b2, eps=1e-10, max_iter=500, x0=x0)
    crossed = next((k for k, res, step in journal if res > 1), None)
    print(f"{name} | {crossed} | {status} | последняя невязка {journal[-1][1]}")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, journal, title in (
    (axes[0], j1, "как есть"),
    (axes[1], j2, "после перестановки"),
):
    ks, res = [], []
    for k, r, step in journal:
        if not np.isfinite(r) or r <= 0 or r > 1e150:
            break
        ks.append(k)
        res.append(r)
    ax.semilogy(ks, res, color="steelblue")
    ax.set_title(title)
    ax.set_xlabel("итерация")
    ax.set_ylabel("невязка")
    ax.grid(True, which="both", alpha=0.3)
plt.tight_layout()
fig.savefig("task2_невязка.png", dpi=150, bbox_inches="tight")
plt.close()
print("График: task2_невязка.png")
print("решение numpy", np.linalg.solve(A, b))
