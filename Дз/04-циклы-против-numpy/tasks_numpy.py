import time
import tracemalloc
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


def normals(n, seed=42):
    rng = np.random.default_rng(seed)
    return rng.normal(size=n)


def matrix(rows, cols, seed=42):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(rows, cols))


def numpy_sum(arr):
    return arr.sum()


print("Задача 1. Сумма, NumPy")
for n in (100_000, 1_000_000, 10_000_000):
    a = normals(n)
    result, t = measure(numpy_sum, a)
    print(f"n={n}: {t * 1000:10.2f} мс   сумма = {result:.6f}")
print("a.sum() считает ту же сумму без цикла в коде. На n = 100000 время уже доли миллисекунды, дальше оно растёт вместе с массивом, но остаётся намного меньше прохода на чистом Python. Одна строка вместо цикла.")


def numpy_mean_std(arr):
    return arr.mean(), arr.std()


print("\nЗадача 2. Среднее и std, n = 1000000")
a = normals(1_000_000)
(mean, std), t = measure(numpy_mean_std, a)
print(f"{t * 1000:10.2f} мс   mean = {mean:.12f}   std = {std:.12f}")
print("mean и std заменяют сумму, сумму квадратов и формулу. std без ddof делит на n, как ручная формула. Читается короче: две функции, без накопления в переменных.")


def numpy_sin(arr):
    return np.sin(arr) + arr ** 2


print("\nЗадача 3. sin(x) + x^2, n = 1000000")
result, t = measure(numpy_sin, a)
print(f"{t * 1000:10.2f} мс   первый элемент = {result[0]:.6f}")
print("np.sin и квадрат применяются ко всему массиву сразу. Формула выглядит так же, как на бумаге. Отдельный список и вызов math.sin на каждый элемент не нужны.")


def numpy_clip(arr):
    return np.clip(arr, 0, 1)


print("\nЗадача 4. Clip на [0, 1], n = 1000000")
changed = int(np.sum((a < 0) | (a > 1)))
result, t = measure(numpy_clip, a)
print(f"{t * 1000:10.2f} мс   изменено = {changed}   первый = {result[0]:.6f}")
print("np.clip обрезает массив в границы 0 и 1. Сколько элементов вышло за границы, считается маской, без if внутри цикла. Запись короче варианта с if/elif.")


def numpy_sum_rows(mat):
    return mat.sum(axis=1)


print("\nЗадача 5. Сумма по строкам, 100000 x 10")
m = matrix(100_000, 10)
result, t = measure(numpy_sum_rows, m)
print(f"{t * 1000:10.2f} мс   первая строка = {result[0]:.6f}")
print("m.sum(axis=1) — одна строка вместо двойного цикла. axis=1 значит, что складываются элементы внутри строки. По объёму кода это 1 строка против примерно 7 у цикла.")


def numpy_center(mat):
    return mat - mat.mean(axis=0)


print("\nЗадача 6. Вычесть среднее столбца")
result, t = measure(numpy_center, m)
print(f"{t * 1000:10.2f} мс   первая ячейка = {result[0, 0]:.6f}")
print("Среднее по axis=0 — это среднее каждого столбца. Вычитание само растягивает эти 10 чисел на все строки. Отдельный цикл по столбцам и новая таблица в коде не нужны.")


def numpy_max(arr):
    return arr.max(), int(arr.argmax())


print("\nЗадача 7. Максимум и индекс, n = 1000000")
a = normals(1_000_000)
(max_val, max_idx), t = measure(numpy_max, a)
print(f"{t * 1000:10.2f} мс   max = {max_val:.6f}   idx = {max_idx}")
print("max и argmax за один смысл заменяют переменные max_val и max_idx. Не нужно помнить, с какого элемента начинать. На миллионе чисел это быстрее ручного прохода.")


def numpy_filter(arr):
    return arr[arr > 0]


def peak(fn, x):
    tracemalloc.start()
    result = fn(x)
    _, top = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return result, top


print("\nЗадача 8. Оставить x > 0")
result, t = measure(numpy_filter, a)
_, mem = peak(numpy_filter, a)
print(f"{t * 1000:10.2f} мс   элементов {result.size}   память {mem / 1024 / 1024:.2f} МБ")
print("Маска a[a > 0] оставляет плотный массив float64, 8 байт на число. На полмиллионе отобранных чисел это около 5 МБ. Запись короче спискового включения и не собирает список ссылок.")


def numpy_abs(arr):
    arr[arr < 0] *= -1
    return arr


def measure_copy(fn, x, repeat=3):
    best = float("inf")
    result = None
    for _ in range(repeat):
        data = x.copy()
        t0 = time.perf_counter()
        result = fn(data)
        t1 = time.perf_counter()
        best = min(best, t1 - t0)
    return result, best


print("\nЗадача 9. Модуль на месте")
result, t = measure_copy(numpy_abs, a)
print(f"{t * 1000:10.2f} мс   отрицательных осталось {int(np.sum(result < 0))}")
print("a[a < 0] *= -1 меняет отрицательные числа в том же массиве. Копия делается до замера, иначе повторный запуск уже не найдёт отрицательных. Новый массив из abs не создаётся.")


def numpy_mask(arr):
    return arr[(arr > -1) & (arr < 1)]


print("\nЗадача 10. Элементы между -1 и 1")
result, t = measure(numpy_mask, a)
print(f"{t * 1000:10.2f} мс   элементов {result.size}")
try:
    print(a[a > -1 & a < 1])
except Exception as err:
    print("без скобок:", type(err).__name__)
print("В NumPy нельзя написать -1 < a < 1. Нужны две маски и &: (a > -1) & (a < 1). Скобки обязательны, без них получается TypeError. Со скобками выборка та же, что у цикла, и быстрее.")
