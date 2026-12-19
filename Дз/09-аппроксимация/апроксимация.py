import numpy as np
import matplotlib.pyplot as plt


def least_squares_linear(x, y):
    n = len(x)
    sum_x = np.sum(x)
    sum_y = np.sum(y)
    sum_xx = np.sum(x * x)
    sum_xy = np.sum(x * y)
    a = (n * sum_xy - sum_x * sum_y) / (n * sum_xx - sum_x ** 2)
    b = (sum_y - a * sum_x) / n
    return a, b


def metrics(y, y_pred):
    residuals = y - y_pred
    ss_res = np.sum(residuals ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot
    rmse = np.sqrt(ss_res / len(y))
    return residuals, r2, rmse


print("Задача 1")
rng = np.random.default_rng(0)
n = 30
x = rng.uniform(0, 10, n)
y = 3.0 * x + 2.0 + rng.normal(0, 1.5, n)
y[15] = y[15] + 20

a1, b1 = least_squares_linear(x, y)
y1 = a1 * x + b1
res1, r2_1, rmse_1 = metrics(y, y1)

mask = np.ones(n, dtype=bool)
mask[15] = False
a2, b2 = least_squares_linear(x[mask], y[mask])
y2 = a2 * x + b2
res2, r2_2, rmse_2 = metrics(y[mask], y2[mask])

print(f"{'случай':<14} | {'a':>8} | {'b':>8} | {'R2':>8} | {'RMSE':>8}")
print(f"{'с выбросом':<14} | {a1:8.4f} | {b1:8.4f} | {r2_1:8.4f} | {rmse_1:8.4f}")
print(f"{'без выброса':<14} | {a2:8.4f} | {b2:8.4f} | {r2_2:8.4f} | {rmse_2:8.4f}")
print(f"{'истина':<14} | {3.0:8.4f} | {2.0:8.4f} | {'—':>8} | {1.5:8.4f}")
print(f"остаток в i=15: {res1[15]:.4f}")
print(f"x[15] = {x[15]:.4f}, y[15] = {y[15]:.4f}")

order = np.argsort(x)
fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(x, y, color="steelblue", alpha=0.7, label="наблюдения")
ax.scatter([x[15]], [y[15]], color="black", s=60, zorder=3, label="выброс i=15")
ax.plot(x[order], (a1 * x + b1)[order], "r-", lw=2, label=f"все 30: y = {a1:.3f}x + {b1:.3f}")
ax.plot(x[order], (a2 * x + b2)[order], "g--", lw=2, label=f"без i=15: y = {a2:.3f}x + {b2:.3f}")
ax.plot(x[order], (3 * x + 2)[order], "k:", lw=1, label="истина: y = 3x + 2")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_title("МНК-прямая с выбросом и без него")
ax.grid(True, alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig("задача1_прямая.png", dpi=150, bbox_inches="tight")
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].scatter(y1, res1, alpha=0.7, color="crimson")
axes[0].scatter([y1[15]], [res1[15]], color="black", s=60, zorder=3, label="выброс i=15")
axes[0].axhline(0, color="black", lw=1, linestyle="--")
axes[0].set_title(f"С выбросом, a={a1:.3f}, b={b1:.3f}")
axes[0].set_xlabel("прогноз")
axes[0].set_ylabel("остаток")
axes[0].grid(True, alpha=0.3)
axes[0].legend()
axes[1].scatter(y2[mask], res2, alpha=0.7, color="steelblue")
axes[1].axhline(0, color="black", lw=1, linestyle="--")
axes[1].set_title(f"Без i=15, a={a2:.3f}, b={b2:.3f}")
axes[1].set_xlabel("прогноз")
axes[1].set_ylabel("остаток")
axes[1].grid(True, alpha=0.3)
plt.tight_layout()
fig.savefig("задача1_остатки.png", dpi=150, bbox_inches="tight")
plt.close()

print("\nЗадача 2")
rng = np.random.default_rng(1)
n = 40
x = rng.uniform(-5, 5, n)
y = 0.5 * x**2 + x + 3.0 + rng.normal(0, 1.0, n)

a, b = least_squares_linear(x, y)
pred_lin = a * x + b
res_lin, r2_lin, rmse_lin = metrics(y, pred_lin)

coef2 = np.polyfit(x, y, deg=2)
pred_quad = np.polyval(coef2, x)
res_quad, r2_quad, rmse_quad = metrics(y, pred_quad)

coef3 = np.polyfit(x, y, deg=3)
pred_cub = np.polyval(coef3, x)
res_cub, r2_cub, rmse_cub = metrics(y, pred_cub)

print(f"{'модель':<14} | {'R2':>8} | {'RMSE':>8} | коэффициенты")
print(f"{'линейная':<14} | {r2_lin:8.4f} | {rmse_lin:8.4f} | a={a:.4f}, b={b:.4f}")
print(f"{'квадратичная':<14} | {r2_quad:8.4f} | {rmse_quad:8.4f} | "
      f"a={coef2[0]:.4f}, b={coef2[1]:.4f}, c={coef2[2]:.4f}")
print(f"{'кубическая':<14} | {r2_cub:8.4f} | {rmse_cub:8.4f} | "
      f"{coef3[0]:.4f}, {coef3[1]:.4f}, {coef3[2]:.4f}, {coef3[3]:.4f}")
print(f"{'истина':<14} | {'—':>8} | {1.0:8.4f} | 0.5, 1.0, 3.0")

xs = np.linspace(-5, 5, 300)
true_line = 0.5 * xs**2 + xs + 3.0
fits = [
    ("Линейная", a * xs + b, pred_lin, res_lin, r2_lin),
    ("Квадратичная", np.polyval(coef2, xs), pred_quad, res_quad, r2_quad),
    ("Кубическая", np.polyval(coef3, xs), pred_cub, res_cub, r2_cub),
]
fig, axes = plt.subplots(3, 2, figsize=(11, 12))
for row, (name, curve, pred, res, r2) in enumerate(fits):
    axes[row, 0].scatter(x, y, color="steelblue", alpha=0.7, label="наблюдения")
    axes[row, 0].plot(xs, true_line, "k--", lw=1, label="истина")
    axes[row, 0].plot(xs, curve, "r-", lw=2, label="модель")
    axes[row, 0].set_title(f"{name}, R2 = {r2:.3f}")
    axes[row, 0].set_xlabel("x")
    axes[row, 0].set_ylabel("y")
    axes[row, 0].grid(True, alpha=0.3)
    axes[row, 0].legend(fontsize=8)
    axes[row, 1].scatter(x, res, color="crimson", alpha=0.7)
    axes[row, 1].axhline(0, color="black", lw=1, linestyle="--")
    axes[row, 1].set_title(f"Остатки, {name.lower()}")
    axes[row, 1].set_xlabel("x")
    axes[row, 1].set_ylabel("остаток")
    axes[row, 1].grid(True, alpha=0.3)
plt.tight_layout()
fig.savefig("задача2_модели.png", dpi=150, bbox_inches="tight")
plt.close()
