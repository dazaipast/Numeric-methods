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


def loop_sum_rows(mat):
    result = [0.0] * mat.shape[0]
    for i in range(mat.shape[0]):
        s = 0.0
        for j in range(mat.shape[1]):
            s += mat[i, j]
        result[i] = s
    return result


def numpy_sum_rows(mat):
    return mat.sum(axis=1)


print("Задача 5. Сумма по строкам, форма (100000, 10)")
rng = np.random.default_rng(42)
m = rng.normal(size=(100_000, 10))
r_loop, t_loop = measure(loop_sum_rows, m)
r_numpy, t_numpy = measure(numpy_sum_rows, m)
print(f"цикл:   {t_loop * 1000:10.2f} мс")
print(f"NumPy:  {t_numpy * 1000:10.2f} мс")
print(f"ускорение: {t_loop / t_numpy:.1f}×")
print("результаты совпадают:", np.allclose(r_loop, r_numpy))
print("строк кода: цикл 7, NumPy 1")
print("Двойной цикл прямо повторяет формулу, но его долго читать и долго считать. m.sum(axis=1) короче и сразу говорит, что сумма идёт по строкам.")


def loop_center(mat):
    rows, cols = mat.shape
    means = [0.0] * cols
    for j in range(cols):
        s = 0.0
        for i in range(rows):
            s += mat[i, j]
        means[j] = s / rows
    out = []
    for i in range(rows):
        row = []
        for j in range(cols):
            row.append(mat[i, j] - means[j])
        out.append(row)
    return out


def numpy_center(mat):
    return mat - mat.mean(axis=0)


print("\nЗадача 6. Вычесть среднее столбца, форма (100000, 10)")
r_loop, t_loop = measure(loop_center, m)
r_numpy, t_numpy = measure(numpy_center, m)
print(f"цикл:   {t_loop * 1000:10.2f} мс")
print(f"NumPy:  {t_numpy * 1000:10.2f} мс")
print(f"ускорение: {t_loop / t_numpy:.1f}×")
print("результаты совпадают:", np.allclose(r_loop, r_numpy))
print("В цикле сначала среднее каждого столбца, потом вычитание в новой таблице. NumPy делает это одной строкой: среднее столбцов само растягивается на все строки. Так короче и сложнее ошибиться в индексе.")


def loop_max(arr):
    max_val = arr[0]
    max_idx = 0
    for i in range(1, len(arr)):
        if arr[i] > max_val:
            max_val = arr[i]
            max_idx = i
    return max_val, max_idx


def numpy_max(arr):
    return arr.max(), arr.argmax()


print("\nЗадача 7. Максимум и его индекс, n = 1000000")
rng = np.random.default_rng(42)
a = rng.normal(size=1_000_000)
r_loop, t_loop = measure(loop_max, a)
r_numpy, t_numpy = measure(numpy_max, a)
print(f"цикл:   {t_loop * 1000:10.2f} мс   max = {r_loop[0]:.6f}   idx = {r_loop[1]}")
print(f"NumPy:  {t_numpy * 1000:10.2f} мс   max = {r_numpy[0]:.6f}   idx = {r_numpy[1]}")
print(f"ускорение: {t_loop / t_numpy:.1f}×")
print("результаты совпадают:", r_loop[1] == r_numpy[1] and np.isclose(r_loop[0], r_numpy[0]))
print("Цикл сам хранит значение и индекс, это понятно, но легко забыть стартовать с нулевого элемента. max и argmax делают то же самое двумя вызовами и быстрее на длинном массиве.")


def loop_filter(arr):
    return [x for x in arr if x > 0]


def numpy_filter(arr):
    return arr[arr > 0]


def peak_mem(fn, x):
    tracemalloc.start()
    result = fn(x)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return result, peak


print("\nЗадача 8. Оставить только x > 0, n = 1000000")
r_loop, t_loop = measure(loop_filter, a)
r_numpy, t_numpy = measure(numpy_filter, a)
_, mem_loop = peak_mem(loop_filter, a)
_, mem_numpy = peak_mem(numpy_filter, a)
print(f"цикл:   {t_loop * 1000:10.2f} мс   элементов {len(r_loop)}   память {mem_loop / 1024 / 1024:.2f} МБ")
print(f"NumPy:  {t_numpy * 1000:10.2f} мс   элементов {r_numpy.size}   память {mem_numpy / 1024 / 1024:.2f} МБ")
print(f"ускорение: {t_loop / t_numpy:.1f}×")
print("результаты совпадают:", np.allclose(r_loop, r_numpy))
print("Список собирает отдельные объекты Python, поэтому памяти больше. Маска a[a > 0] оставляет плотный массив float64. Запись с маской короче, чем списковое включение, и быстрее.")


def loop_abs(arr):
    for i in range(len(arr)):
        if arr[i] < 0:
            arr[i] = -arr[i]
    return arr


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


print("\nЗадача 9. Модуль на месте, n = 1000000")
r_loop, t_loop = measure_copy(loop_abs, a)
r_numpy, t_numpy = measure_copy(numpy_abs, a)
print(f"цикл:   {t_loop * 1000:10.2f} мс")
print(f"NumPy:  {t_numpy * 1000:10.2f} мс")
print(f"ускорение: {t_loop / t_numpy:.1f}×")
print("результаты совпадают:", np.allclose(r_loop, r_numpy))
print("Оба варианта меняют сам массив, копия делается до замера, иначе второй повтор уже нечего менять. Цикл проверяет каждый индекс. Запись a[a < 0] *= -1 короче и не строит новый массив.")


def loop_mask(arr):
    return [x for x in arr if -1 < x < 1]


def numpy_mask(arr):
    return arr[(arr > -1) & (arr < 1)]


print("\nЗадача 10. Элементы между -1 и 1, n = 1000000")
r_loop, t_loop = measure(loop_mask, a)
r_numpy, t_numpy = measure(numpy_mask, a)
print(f"цикл:   {t_loop * 1000:10.2f} мс   элементов {len(r_loop)}")
print(f"NumPy:  {t_numpy * 1000:10.2f} мс   элементов {r_numpy.size}")
print(f"ускорение: {t_loop / t_numpy:.1f}×")
print("результаты совпадают:", np.allclose(r_loop, r_numpy))
try:
    print(a[a > -1 & a < 1])
except Exception as err:
    print("без скобок:", type(err).__name__)
print("В Python пишется -1 < x < 1, это читается как обычное неравенство. В NumPy так нельзя: & важнее сравнений, скобки обязательны, иначе выражение ломается. Со скобками маска делает то же, что цикл, но быстрее.")
