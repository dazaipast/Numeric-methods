import math
import random
import time
import tracemalloc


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
    rnd = random.Random(seed)
    data = [0.0] * n
    for i in range(n):
        data[i] = rnd.gauss(0.0, 1.0)
    return data


def matrix(rows, cols, seed=42):
    rnd = random.Random(seed)
    return [[rnd.gauss(0.0, 1.0) for _ in range(cols)] for _ in range(rows)]


def loop_sum(arr):
    total = 0.0
    for x in arr:
        total += x
    return total


print("Задача 1. Сумма, только Python")
for n in (100_000, 1_000_000, 10_000_000):
    a = normals(n)
    result, t = measure(loop_sum, a)
    print(f"n={n}: {t * 1000:10.2f} мс   сумма = {result:.6f}")
print("Сумма копится в обычном цикле. От n = 100000 до n = 10000000 чисел становится в 100 раз больше, и время тоже вырастает примерно в 100 раз: цикл идёт по каждому элементу отдельно.")


def loop_mean_std(arr):
    n = len(arr)
    total = 0.0
    total_sq = 0.0
    for x in arr:
        total += x
        total_sq += x * x
    mean = total / n
    var = total_sq / n - mean * mean
    if var < 0.0:
        var = 0.0
    return mean, math.sqrt(var)


print("\nЗадача 2. Среднее и std, n = 1000000")
a = normals(1_000_000)
(mean, std), t = measure(loop_mean_std, a)
print(f"{t * 1000:10.2f} мс   mean = {mean:.12f}   std = {std:.12f}")
print("Среднее — сумма, делённая на длину. Std считается из суммы квадратов: корень из среднего квадрата минус квадрат среднего. Формула длиннее, чем вызов готовой функции, зато видно каждый шаг.")


def loop_sin(arr):
    out = [0.0] * len(arr)
    for i, x in enumerate(arr):
        out[i] = math.sin(x) + x * x
    return out


print("\nЗадача 3. sin(x) + x^2, n = 1000000")
result, t = measure(loop_sin, a)
print(f"{t * 1000:10.2f} мс   первый элемент = {result[0]:.6f}")
print("math.sin вызывается на каждое число, рядом прибавляется квадрат, результат кладётся в новый список. Читается прямо, но на миллионе элементов вызовов очень много.")


def loop_clip(arr):
    out = [0.0] * len(arr)
    changed = 0
    for i, x in enumerate(arr):
        if x < 0:
            out[i] = 0.0
            changed += 1
        elif x > 1:
            out[i] = 1.0
            changed += 1
        else:
            out[i] = x
    return out, changed


print("\nЗадача 4. Clip на [0, 1], n = 1000000")
(clipped, changed), t = measure(loop_clip, a)
print(f"{t * 1000:10.2f} мс   изменено = {changed}   первый = {clipped[0]:.6f}")
print("Цикл с if/elif обрезает значение и сразу считает, сколько чисел вышло за [0, 1]. Понятно по шагам, на длинном массиве медленно из-за проверки каждого элемента.")


def loop_sum_rows(mat):
    result = [0.0] * len(mat)
    for i in range(len(mat)):
        s = 0.0
        for x in mat[i]:
            s += x
        result[i] = s
    return result


print("\nЗадача 5. Сумма по строкам, 100000 x 10")
m = matrix(100_000, 10)
result, t = measure(loop_sum_rows, m)
print(f"{t * 1000:10.2f} мс   первая строка = {result[0]:.6f}")
print("Двойной цикл: внешний по строкам, внутренний складывает 10 чисел. Это 7 строк кода на простое действие. На 100000 строках время уже заметное.")


def loop_center(mat):
    rows = len(mat)
    cols = len(mat[0])
    means = [0.0] * cols
    for j in range(cols):
        s = 0.0
        for i in range(rows):
            s += mat[i][j]
        means[j] = s / rows
    out = []
    for i in range(rows):
        row = [0.0] * cols
        for j in range(cols):
            row[j] = mat[i][j] - means[j]
        out.append(row)
    return out


print("\nЗадача 6. Вычесть среднее столбца")
result, t = measure(loop_center, m)
print(f"{t * 1000:10.2f} мс   первая ячейка = {result[0][0]:.6f}")
print("Сначала среднее каждого столбца отдельным проходом, потом вычитание в новой таблице. Индексы легко перепутать, код длинный, память уходит на новый список списков.")


def loop_max(arr):
    max_val = arr[0]
    max_idx = 0
    for i in range(1, len(arr)):
        if arr[i] > max_val:
            max_val = arr[i]
            max_idx = i
    return max_val, max_idx


print("\nЗадача 7. Максимум и индекс, n = 1000000")
a = normals(1_000_000)
(max_val, max_idx), t = measure(loop_max, a)
print(f"{t * 1000:10.2f} мс   max = {max_val:.6f}   idx = {max_idx}")
print("Один проход помнит и значение, и индекс. Старт с нулевого элемента обязателен, иначе первый максимум потеряется. Код простой, но весь массив всё равно проходится в Python.")


def loop_filter(arr):
    return [x for x in arr if x > 0]


def peak(fn, x):
    tracemalloc.start()
    result = fn(x)
    _, top = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return result, top


print("\nЗадача 8. Оставить x > 0")
result, t = measure(loop_filter, a)
_, mem = peak(loop_filter, a)
print(f"{t * 1000:10.2f} мс   элементов {len(result)}   память {mem / 1024 / 1024:.2f} МБ")
print("Списковое включение читается легко: оставить те x, что больше нуля. Новый список хранит ссылки на уже существующие числа, поэтому пик памяти — это в основном сам список, а не копия каждого float.")


def loop_abs(arr):
    for i in range(len(arr)):
        if arr[i] < 0:
            arr[i] = -arr[i]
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
result, t = measure_copy(loop_abs, a)
neg = 0
for x in result:
    if x < 0:
        neg += 1
print(f"{t * 1000:10.2f} мс   отрицательных осталось {neg}")
print("Цикл меняет сам список: отрицательное число заменяется на противоположное. Копия делается до замера, иначе со второго раза менять уже нечего. Запись короткая, проход всё равно по всем индексам.")


def loop_mask(arr):
    return [x for x in arr if -1 < x < 1]


print("\nЗадача 10. Элементы между -1 и 1")
result, t = measure(loop_mask, a)
print(f"{t * 1000:10.2f} мс   элементов {len(result)}")
print("Условие -1 < x < 1 в Python читается как обычная фраза. Список строится за один проход. На миллионе чисел это медленнее готовой маски, зато скобки и оператор & не нужны.")
