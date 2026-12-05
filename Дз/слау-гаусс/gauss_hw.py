import numpy as np


def show(title, aug):
    print(title)
    print(np.array2string(aug, precision=6, suppress_small=True))


def back_sub(aug):
    n = aug.shape[0]
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (aug[i, -1] - aug[i, i + 1:n] @ x[i + 1:]) / aug[i, i]
    return x


def gauss_solve(A, b, pivoting=False):
    n = A.shape[0]
    aug = np.column_stack([A.astype(float), b.astype(float)])
    swaps = 0
    show("старт", aug)
    for k in range(n - 1):
        if pivoting:
            pivot = k + int(np.argmax(np.abs(aug[k:, k])))
            if pivot != k:
                aug[[k, pivot]] = aug[[pivot, k]]
                swaps += 1
                print(f"шаг {k + 1}: перестановка строк {k + 1} и {pivot + 1}")
        if aug[k, k] == 0:
            print(f"шаг {k + 1}: ведущий элемент 0")
            return None, swaps
        for i in range(k + 1, n):
            factor = aug[i, k] / aug[k, k]
            aug[i, k:] = aug[i, k:] - factor * aug[k, k:]
            print(f"шаг {k + 1}: строка {i + 1} -= {factor:.6g} * строка {k + 1}")
        show(f"после шага {k + 1}", aug)
    x = back_sub(aug)
    print("решение", x)
    print("перестановок", swaps)
    return x, swaps


def dominant(A):
    ok = True
    for i in range(A.shape[0]):
        diag = abs(A[i, i])
        rest = np.sum(np.abs(A[i])) - diag
        good = diag > rest
        ok = ok and good
        print(f"строка {i + 1}: |{A[i, i]}| > {rest} -> {good}")
    return ok


def check(name, A, b, x):
    ref = np.linalg.solve(A, b)
    err = np.linalg.norm(x - ref)
    residual = np.linalg.norm(A @ x - b)
    print(name)
    print("numpy", ref)
    print("совпадает", np.allclose(x, ref))
    print("ошибка", err)
    print("невязка", residual)
    return ref, err


print("Задача 1")
A1 = np.array([
    [2, 4, -2],
    [1, 3, 1],
    [3, 5, -3],
], dtype=float)
b1 = np.array([2, 7, 1], dtype=float)
print("расширенная матрица")
print(np.column_stack([A1, b1]))
print("det", np.linalg.det(A1))
print("rank", np.linalg.matrix_rank(A1))
print("cond", np.linalg.cond(A1))

print("\nБез pivoting")
x_plain, swaps_plain = gauss_solve(A1, b1, pivoting=False)
check("без pivoting", A1, b1, x_plain)

print("\nС pivoting")
x_piv, swaps_piv = gauss_solve(A1, b1, pivoting=True)
check("с pivoting", A1, b1, x_piv)

print("\nЗадача 2")
systems = {
    "A": (
        np.array([[10, 2, 1], [1, 8, 2], [2, 1, 12]], dtype=float),
        np.array([13, 11, 15], dtype=float),
    ),
    "B": (
        np.array([[1, 2, 10], [2, 8, 1], [12, 1, 2]], dtype=float),
        np.array([13, 11, 15], dtype=float),
    ),
}
for name, (A, b) in systems.items():
    print(f"\nСистема {name}")
    print("преобладание", dominant(A))
    print("det", np.linalg.det(A))
    print("rank", np.linalg.matrix_rank(A))
    print("cond", np.linalg.cond(A))
    print("без pivoting")
    x0, s0 = gauss_solve(A, b, pivoting=False)
    check("без pivoting", A, b, x0)
    print("с pivoting")
    x1, s1 = gauss_solve(A, b, pivoting=True)
    check("с pivoting", A, b, x1)
