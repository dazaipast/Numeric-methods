import math
import matplotlib.pyplot as plt
import numpy as np
def f(x):
    return math.exp(x) - 3 * x

# 1. локализация корней на [0, 2]
print("Значения на отрезках по точкам:")
for x in [0, 0.5, 1, 1.5, 2]:
    print(f"x = {x} -- f(x) = {f(x)}",)
print("Смена знака происходит на отрезке [0, 1] (с + на - ) и  [1, 2] (с - на + )")

# 2. одна итерация половинного деления на [0, 1]
a, b = 0.0, 1.0
m = (a + b) / 2
print(f"Итерация на отрезке [0,1], середина = {m}, f(m) = {f(m)}")
if f(a) * f(m) < 0:
    b = m
else:
    a = m
print(f"Новый отрезок[{a},{b}]")

# 3. округление до 3 знаков и погрешности округления
rounded = round(m,3)
print("Округление ",m,": ", rounded)
print("Абсолютная погрешность округления:",abs(m-rounded))
print("Относительная погрешность округления:",abs(m-rounded)/abs(m))


# 4. влияние широкого интервала
print("Широкий отрезок увеличивает число делений ,а соответственно и число итераций\nТакже при широком диапозоне отрезка может содержаться больше 1ого корня\nИ без смены знака невозможно определить находится ли корень на данном отрезке")

#5 график
xs = np.linspace(0, 2, 400)
plt.figure(figsize=(8, 5))
plt.plot(xs, f(xs), label="f(x) = e^x - 3x")
plt.axhline(0, color="black", linewidth=0.8)

plt.axvline(a, color="gray", linestyle="--", label="концы [0, 1]")
plt.axvline(b, color="gray", linestyle="--")
plt.axvline(m, color="red", linestyle="--", label="середина m = 0.5")
plt.axvspan(m, b, color="orange", alpha=0.2, label="новый отрезок [0.5, 1]")

plt.plot([a, m, b], [f(a), f(m), f(b)], "o")
plt.xlabel("x")
plt.ylabel("f(x)")
plt.title("Бисекция на [0, 1]")
plt.grid(True)
plt.legend()
plt.savefig("bilet_9_bisection.png", dpi=150)
plt.show()