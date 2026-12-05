import math
import time
import numpy as np


def measure(fn, x, repeat=3):
    best = float("inf")
    result = None
    for _ in range(repeat):
        t0 = time.perf_counter()
        result = fn(x)
        t1 = time.perf_counter()
        best = min(best, t1 - t0)
    return result, best


def loop_sum(arr):
    total = 0.0
    for x in arr:
        total += x
    return total


def numpy_sum(arr):
    return arr.sum()


print("Задача 1. Сумма")
print("n | цикл, мс | NumPy, мс | ускорение | совпало")
for n in (100_000, 1_000_000, 10_000_000):
    rng = np.random.default_rng(42)
    a = rng.normal(size=n)
    r_loop, t_loop = measure(loop_sum, a)
    r_numpy, t_numpy = measure(numpy_sum, a)
    speed = t_loop / t_numpy
    same = np.isclose(r_loop, r_numpy)
    print(f"{n} | {t_loop * 1000:10.2f} | {t_numpy * 1000:10.2f} | {speed:8.1f} | {same}")
print("Цикл делает шаг на каждый элемент в Python, NumPy считает сумму в C. Разница больше 10 раз уже на n = 100000. На больших n NumPy тоже быстрее, но множитель не растёт ровно с n: на коротком массиве время NumPy крошечное, и ускорение выглядит больше, чем на миллионе. Цикл длиннее, NumPy — одна строка.")


def loop_mean_std(arr):
    n = 0
    total = 0.0
    total_sq = 0.0
    for x in arr:
        n += 1
        total += x
        total_sq += x * x
    mean = total / n
    var = total_sq / n - mean * mean
    if var < 0:
        var = 0.0
    return mean, var ** 0.5


def numpy_mean_std(arr):
    return arr.mean(), arr.std()


print("\nЗадача 2. Среднее и std, n = 1000000")
rng = np.random.default_rng(42)
a = rng.normal(size=1_000_000)
r_loop, t_loop = measure(loop_mean_std, a)
r_numpy, t_numpy = measure(numpy_mean_std, a)
print(f"цикл:   {t_loop * 1000:10.2f} мс   mean = {r_loop[0]:.12f}   std = {r_loop[1]:.12f}")
print(f"NumPy:  {t_numpy * 1000:10.2f} мс   mean = {r_numpy[0]:.12f}   std = {r_numpy[1]:.12f}")
print(f"ускорение: {t_loop / t_numpy:.1f}×")
print("совпало до 1e-12:", np.allclose(r_loop, r_numpy, atol=1e-12, rtol=0))
print("Цикл сам копит сумму и сумму квадратов, формула std та же, что у np.std без ddof. NumPy короче: две функции вместо цикла и формулы. На миллионе элементов цикл заметно медленнее.")


def loop_sin(arr):
    out = [0.0] * len(arr)
    for i, x in enumerate(arr):
        out[i] = math.sin(x) + x * x
    return out


def numpy_sin(arr):
    return np.sin(arr) + arr ** 2


print("\nЗадача 3. sin(x) + x^2, n = 1000000")
r_loop, t_loop = measure(loop_sin, a)
r_numpy, t_numpy = measure(numpy_sin, a)
print(f"цикл:   {t_loop * 1000:10.2f} мс")
print(f"NumPy:  {t_numpy * 1000:10.2f} мс")
print(f"ускорение: {t_loop / t_numpy:.1f}×")
print("результаты совпадают:", np.allclose(r_loop, r_numpy))
print("В цикле math.sin вызывается на каждое число и результат складывается в список. NumPy считает sin и квадрат сразу по всему массиву. Формула в одну строку читается сразу, цикл занимает несколько строк.")


def loop_clip(arr):
    out = [0.0] * len(arr)
    for i, x in enumerate(arr):
        if x < 0:
            out[i] = 0.0
        elif x > 1:
            out[i] = 1.0
        else:
            out[i] = x
    return out


def numpy_clip(arr):
    return np.clip(arr, 0, 1)


print("\nЗадача 4. Clip на [0, 1], n = 1000000")
changed = int(np.sum((a < 0) | (a > 1)))
r_loop, t_loop = measure(loop_clip, a)
r_numpy, t_numpy = measure(numpy_clip, a)
print("изменено элементов:", changed)
print(f"цикл:   {t_loop * 1000:10.2f} мс")
print(f"NumPy:  {t_numpy * 1000:10.2f} мс")
print(f"ускорение: {t_loop / t_numpy:.1f}×")
print("результаты совпадают:", np.allclose(r_loop, r_numpy))
print("Цикл с if/elif понятен, но на каждый элемент есть проверка в Python. np.clip делает то же самое одной функцией и быстрее. Число изменённых элементов считается маской, без ещё одного прохода по списку.")
