import numpy as np

print("Задача 1")
a = np.arange(60).reshape(3, 4, 5)
print("shape", a.shape)
print("ndim", a.ndim)
print("size", a.size)
print("dtype", a.dtype)
print("strides", a.strides)
print("C_CONTIGUOUS", a.flags["C_CONTIGUOUS"])
print("В strides три числа: 160, 40 и 8. Это сколько байт нужно перешагнуть до следующего блока, следующей строки и следующего элемента. int64 занимает 8 байт, в строке 5 чисел, в блоке 4 строки. size = 60, потому что 3 * 4 * 5 = 60.")

print("\nЗадача 2")
a = np.array([1, 2, 3, 4])
print(a / 2)
print(a // 2)
print(a / 2.0)
print(a.dtype)
print((a / 2).dtype)
print((a // 2).dtype)
print("a после деления", a)
b = np.array([1, 2, 3], dtype=np.int8)
print(b + 127)
print((b + 127).dtype)
print("a / 2 не меняет a: деление возвращает новый массив, исходный остаётся int. b + 127 для int8 не помещается: максимум 127, лишнее замыкается по кругу, поэтому числа становятся отрицательными. NumPy так устроен для целых фиксированного размера и ошибку не бросает.")

print("\nЗадача 3")
e32 = float(np.float32(0.1)) - 0.1
e64 = float(np.float64(0.1)) - 0.1
print(repr(e32), format(e32, ".20e"))
print(repr(e64), format(e64, ".20e"))
print("ошибка float32", abs(e32))
print("ошибка float64", abs(e64))
if e64 != 0:
    print("float32 хуже в", abs(e32) / abs(e64), "раз")
else:
    print("float64 совпал с обычным float, его ошибка 0. Ошибка float32 равна", abs(e32))
print("float32 хватает для картинок, графиков и черновых прикидок. Для корней, накопления погрешности и длинных сумм нужен float64: у float32 слишком мало знаков.")

print("\nЗадача 4")
z64 = np.zeros((2, 3), dtype=np.float64)
z32 = np.zeros((2, 3), dtype=np.float32)
ones = np.ones((2, 3), dtype=np.int16)
full = np.full((2, 3), 7, dtype=np.uint8)
for arr in (z64, z32, ones, full):
    print(arr.dtype, arr.nbytes)
big64 = np.zeros((1000, 1000), dtype=np.float64)
big32 = np.zeros((1000, 1000), dtype=np.float32)
print("экономия байт", big64.nbytes - big32.nbytes)
print("float32 занимает вдвое меньше памяти, но хранит меньше знаков. Память экономим, когда массив огромный и точности хватает. Если важны знаки после запятой, берём float64.")

print("\nЗадача 5")
a = np.arange(24)
shapes = [(4, 6), (2, 3, 4), (2, 2, 6), (24,)]
cur = a
for shape in shapes:
    cur = cur.reshape(shape)
    print(cur.shape, np.array_equal(a, cur.ravel()))
print("reshape обычно не копирует данные, а меняет shape и strides. Копия нужна, когда массив лежит в памяти не подряд, например после транспонирования, и новую форму из старых шагов не собрать.")
t = np.arange(6).reshape(2, 3).T
flat = t.reshape(6)
print("после .T reshape скопировал", not np.shares_memory(t, flat))

print("\nЗадача 6")
M = np.arange(12).reshape(3, 4)
f = M.flatten()
r = M.ravel()
print("f.base is None", f.base is None)
print("r.base is M", r.base is M)
print("r.base is not None", r.base is not None)
f[0] = 999
print("M после f[0] = 999", M[0, 0])
r[1] = 888
print("M после r[1] = 888", M.ravel()[1])
print("flatten всегда делает копию, исходный массив не портится. ravel по возможности отдаёт view, и запись в него меняет M. ravel берут, когда нужно только читать и жалко память. flatten — когда результат будут менять отдельно.")

print("\nЗадача 7")
v = np.arange(5)
col = v[:, None]
row = v[None, :]
print(col.shape, "столбец: к вектору добавили ось")
print(row.shape, "строка: ось добавили слева")
print(np.squeeze(col).shape, "squeeze убрал ось длины 1")
m = np.arange(6).reshape(2, 3).T
print(m.shape)
print(m)
print("T поменял строки и столбцы местами")
outer = col + row
print(outer.shape)
print(outer)
print("Получилась таблица сумм: элемент i, j равен v[i] + v[j].")

print("\nЗадача 8")
A = np.arange(6).reshape(2, 3)
B = A.T
print("B.base is A", B.base is A)
print("B.base is not None", B.base is not None)
B[0, 1] = 999
print(A)
print(".T не копирует числа, а меняет strides: шаг по строкам и столбцам меняется местами. Поэтому запись в B сразу видна в A.")

print("\nЗадача 9")
A = np.arange(6).reshape(2, 3)
B = np.arange(6).reshape(3, 2)
print("A @ B", (A @ B).shape)
print(A @ B)
print("A.T @ B.T", (A.T @ B.T).shape)
print(A.T @ B.T)
print("A * A", (A * A).shape)
print(A * A)
try:
    print(A * B)
except ValueError as err:
    print("A * B ошибка:", err)
print("* умножает поэлементно и требует, чтобы формы сошлись через broadcasting. @ — это матричное умножение, там стыкуются внутренние размеры. У (2, 3) и (3, 2) поэлементно формы не сходятся.")
D = np.diag([2.0, 3.0, 4.0])
print("для диагональной матрицы * и @ совпали", np.array_equal(D * D, D @ D))

print("\nЗадача 10")
M = np.arange(12).reshape(3, 4)
print(M)
print("sum axis=0", M.sum(axis=0), "свернули строки, остались суммы столбцов")
print("sum axis=1", M.sum(axis=1), "свернули столбцы, остались суммы строк")
print("mean axis=0", M.mean(axis=0), "среднее по каждому столбцу")
print("mean axis=1", M.mean(axis=1), "среднее по каждой строке")
print("argmax axis=0", M.argmax(axis=0), "номер строки максимума в каждом столбце")
print("argmax axis=1", M.argmax(axis=1), "номер столбца максимума в каждой строке")
print("проверка столбцов", np.array_equal(M.sum(axis=0), M[0] + M[1] + M[2]))

print("\nЗадача 11")
X = np.random.default_rng(42).normal(size=(5, 3))
m0 = X.mean(axis=0)
m0k = X.mean(axis=0, keepdims=True)
print(m0.shape, m0k.shape)
print((X - m0).shape, (X - m0k).shape)
s1 = X.std(axis=1)
s1k = X.std(axis=1, keepdims=True)
print(s1.shape, s1k.shape)
rows = (X - X.mean(axis=1, keepdims=True)) / X.std(axis=1, keepdims=True)
print("средние строк", rows.mean(axis=1))
print("std строк", rows.std(axis=1))
print("keepdims оставляет ось длины 1, чтобы среднее или std вычиталось из каждой строки или столбца. Без неё форма (5,) не встаёт вдоль строк (5, 3).")

print("\nЗадача 12")
a = np.arange(10)
b = a[2:5]
b[0] = 999
print("a после правки среза", a)
c = a[2:5].copy()
c[0] = 111
print("a после правки копии", a)
print("Срез — это view: правка куска портит исходный массив. Если обрезать данные для проверки и случайно их изменить, испортится весь эксперимент. View выгоден, когда большой массив только читают и не хотят тратить память. Копия нужна, когда кусок будут менять отдельно от исходных данных.")

print("\nЗадача 13")
a = np.random.default_rng(0).normal(size=20)
print("больше 0:", a[a > 0].size)
print("между -1 и 1:", a[(a > -1) & (a < 1)].size)
print("элементы 0, 5, 10, 15:", a[[0, 5, 10, 15]])
print("выбросы |a| > 2:", a[np.abs(a) > 2])
try:
    print(a[a > 0] & (a < 1))
except TypeError as err:
    print("ошибка без скобок:", err)
a[a < 0] = 0
print(a)
print("a[a > 0] — это уже числа, а (a < 1) — маска из True и False. Оператор & между ними NumPy не выполняет. Со скобками сначала получаются две маски одной длины, и только потом по ним выбираются элементы.")

print("\nЗадача 14")
X = np.random.default_rng(1).normal(size=(100, 3))
X_norm = (X - X.mean(axis=0)) / X.std(axis=0)
print("средние столбцов", X_norm.mean(axis=0))
print("std столбцов", X_norm.std(axis=0))
D = np.sqrt(((X_norm[:, None, :] - X_norm[None, :, :]) ** 2).sum(axis=2))
print("D.shape", D.shape)
print("диагональ около 0", np.allclose(np.diag(D), 0))
print("симметрична", np.allclose(D, D.T))

print("\nЗадача 15")
rng = np.random.default_rng(42)
raw = rng.normal(20, 2, size=(30, 4))
raw[7, 2] = 100
print("shape", raw.shape, "dtype", raw.dtype, "size", raw.size)
mask = np.abs(raw - raw.mean(axis=0)) > 3 * raw.std(axis=0)
print("выбросов", mask.sum())
data = raw.copy()
data[mask] = np.nan
col_mean = np.nanmean(data, axis=0)
data = np.where(np.isnan(data), col_mean, data)
print("после замены выброса", data[7])
turned = data.T
back = turned.T
print("T туда и обратно", back.shape, np.array_equal(back, data))
flat = data.ravel()
restored = flat.reshape(30, 4)
print("ravel и reshape", restored.shape, np.array_equal(restored, data))
print("средние датчиков", data.mean(axis=0))
print("std датчиков", data.std(axis=0))
norm = (data - data.mean(axis=0)) / data.std(axis=0)
print("средние после нормы", norm.mean(axis=0))
print("std после нормы", norm.std(axis=0))
print("copy() понадобился, чтобы заменить выброс и не портить raw. Broadcasting вычел среднее и разделил на std сразу по всем строкам столбца. Ошибка формы была бы, если вычесть среднее строк формы (30,) из массива (30, 4) без keepdims: эта ось не совпадает со столбцами.")
