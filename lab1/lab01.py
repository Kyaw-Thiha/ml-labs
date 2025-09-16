import numpy as np
import matplotlib.pyplot as plot

# |%%--%%| <GCtSnhBg05|PNS7sLY6qS>

# 1) Create 100 equally spaced points between -10 and 10
start = -10
stop = 10
matrix = np.arange(start, stop, (stop - start) / 100)

print(matrix)

# |%%--%%| <PNS7sLY6qS|f7ApwjUWXQ>

# 2) Create a 5x5 zero matrix
matrix = np.zeros([5, 5])
print(matrix)

# |%%--%%| <f7ApwjUWXQ|yBCDd35uIF>

# 3) Create a 3x3 diagonal matrix
diagonal = np.array([100, 4, 16])
matrix = np.diag(diagonal)
print(matrix)

# |%%--%%| <yBCDd35uIF|xqoiCubUpT>

# 4) Create a dense matrix 𝐴
a_matrix = np.array([[1.2, 3.6, 5.9], [7.5, 4.7, 9.1], [8.3, 2.5, 6.0]])
print(a_matrix)

matrix = np.array([1.2, 3.6, 5.9, 7.5, 4.7, 9.1, 8.3, 2.5, 6.0])
matrix = matrix.reshape(3, 3)
print(matrix)

# |%%--%%| <xqoiCubUpT|dCXLwVRL05>

# 5) Multiply the above matrix by vector
matrix = matrix @ [7.5, 8.2, 1.2]
print(matrix)

# |%%--%%| <dCXLwVRL05|XVb5yM9BOZ>

# 6) Solve linear system of 𝐴𝑥 = 𝑏, where 𝐴 is given above and 𝑏 = [15, 4.5, 2.8]
# Hint: check out the documentation of numpy.linalg.inv() function
a_matrix = np.array([[1.2, 3.6, 5.9], [7.5, 4.7, 9.1], [8.3, 2.5, 6.0]])
b_matrix = np.array([15, 4.5, 2.8])
x_matrix = b_matrix @ np.linalg.inv(a_matrix)
print(x_matrix)

# |%%--%%| <XVb5yM9BOZ|R5ghImNTsw>

# 7) Create a 100x1 1D numpy array X filled with random numbers between 0 and 1.
matrix = np.random.rand(100, 1)
print(matrix)

# |%%--%%| <R5ghImNTsw|kOCSVZxTaA>

# 8) Get the shape of Array X.
print(matrix.shape)

# |%%--%%| <kOCSVZxTaA|jFBsUbRiSR>

# 9) Use two different ways to reshape the array X to (100,1) and assign the result to variable X2.
X2_matrix = matrix.reshape([1, 100])
print(X2_matrix.shape)

# |%%--%%| <jFBsUbRiSR|zRGhq0YbqY>

# 10) Modify the first element in X to increment it by 1
print(matrix[0, 0])
matrix[0, 0] += 1
print(matrix[0, 0])

# |%%--%%| <zRGhq0YbqY|KhjYYeZudo>

# 11) What is the value of element [0,0] of X2?
print(X2_matrix[0, 0])

# |%%--%%| <KhjYYeZudo|WtErU3yZw8>

"""
Create two subplots to plot the following functions for 𝑥, 𝑦 ∈ [−5, 5]
𝑓(𝑥, 𝑦) = ln(𝑥2 + 𝑦2)
𝑔(𝑥, 𝑦) = √𝑥 ∗ exp(−𝑥2 − 𝑦2)
Generate contour of these two functions. Experiment with level values of 5, 10, 15, 20,
25, and 30. Read the API of matplotlib.pyplot.contourf and generate filled contour.
"""


def func_f(x: np.ndarray, y: np.ndarray):
    return np.log(x**2 + 2 * (y**2))


def func_g(x: np.ndarray, y: np.ndarray):
    return np.sqrt(np.maximum(0, x)) * np.exp(-(x**2) - y**2)


level = 25
domain = (-level, level)
points_num = 100
x = np.linspace(domain[0], domain[1], points_num)
y = np.linspace(domain[0], domain[1], points_num)
X, Y = np.meshgrid(x, y)

graph_f = func_f(X, Y)
graph_g = func_g(X, Y)

print(X.shape)
print(Y.shape)
print(graph_f.shape)
print(graph_g.shape)

# |%%--%%| <WtErU3yZw8|ZJjhAKayVP>

# Plot of f(x, y)
plot.figure(figsize=(6, 5))
contour_f = plot.contourf(x, y, graph_f)
plot.colorbar(contour_f)
plot.title("f(x, y) = ln(x2 + y2)")
plot.xlabel("x")
plot.ylabel("y")
plot.show()

# |%%--%%| <ZJjhAKayVP|onyqFN1OUP>

# Plot of g(x, y)
plot.figure(figsize=(6, 5))
contour_f = plot.contourf(x, y, graph_g)
plot.colorbar(contour_f)
plot.title("g(x, y) = sqrt(x) * exp(−x2 − y2)")
plot.xlabel("x")
plot.ylabel("y")
plot.show()

# |%%--%%| <onyqFN1OUP|CLw1dGbiBM>
