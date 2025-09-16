r"""°°°
# NumPy Basics

For this course, we will be using NumPy extensively for coding components. This tutorial intends to give everyone a brief overview of what we can do with NumPy.

NumPy is a numerical computing library for Python. "Nearly every scientist working in Python draws on the power of NumPy". It is widely used in research and the industry where machine learning, data processing, data analytics, etc. are required.

Reference: https://numpy.org/doc
°°°"""
# |%%--%%| <GzmeIPNXTd|kgbRIMy8IT>

# first install numpy if not already installed
# !pip install numpy

# |%%--%%| <kgbRIMy8IT|fAkcizP9yT>

import numpy as np

# |%%--%%| <fAkcizP9yT|3PCDG0OXfw>
r"""°°°
## N-D Arrays
NumPy's main object is the homogeneous multidimensional array. In other words, it is a "table" consisting elements of *same type* (usually numbers) that can be indexed by integers. In NumPy, dimensions are known as *axes*. For this course, you will mostly deal with dimensions up to 3.
°°°"""
# |%%--%%| <3PCDG0OXfw|v9FGdnlWKO>

a = np.array([[1, 2, 3], [4, 5, 6]])

print(a)

# print the type of the array
print(a.dtype)

# print the shape (size along each axis) of the array
print(a.shape)

# print the number of dimensions (i.e. rank)
print(a.ndim)

# print total number of entries in the array
print(a.size)

# |%%--%%| <v9FGdnlWKO|8DhknLgrUY>
r"""°°°
## Array Creation
°°°"""
# |%%--%%| <8DhknLgrUY|63HNdwAU9c>

# Create zero array
zero_array = np.zeros(shape=(5, 2))

# Create one array
one_array = np.ones(shape=(5, 2))

# Creating arrays filled with specific values
fill_array = np.full(shape=(5, 2), fill_value=10, dtype=np.float32)

# Create an 5X5 Identity matrix
identity = np.eye(5)

# Create an array containing a sequence of integers from 1 to 10
seq = np.arange(1, 11)

# Create an array containing a sequence of numbers from 0 to 1 spaced by 0.1 including the two end points
seq_2 = np.arange(0, 1.1, 0.1)

print(zero_array)
print(one_array)
print(fill_array)
print(identity)
print(seq)
print(seq_2)

# |%%--%%| <63HNdwAU9c|37lPcSnFNn>
r"""°°°
## Shape Manipulation and Indexing
### 2D arrays
°°°"""
# |%%--%%| <37lPcSnFNn|McB6TIEk4T>

seq = np.arange(1, 13)
print(f"seq = {seq}")

# Reshape to a 2D array of shape (4, 3)
# Note that the new shape needs to match the number of elements in the array
reshaped_seq = seq.reshape((4, 3))
print("reshaped_seq (4X3):")
print(reshaped_seq)

# Transpose a 2D array
reshaped_seq = reshaped_seq.T
print("reshaped_seq (3X4):")
print(reshaped_seq)

# get the first row, second column of reshaped_seq
print(f"element @ row0 and col1: {reshaped_seq[0, 1]}")

# get the first row
print(f"row0 = {reshaped_seq[0]}")

# get the third column
print(f"col2 = {reshaped_seq[:, 2]}")

# get columns 0, 2, 3 of all rows
print("columns 0, 2, 3")
print(reshaped_seq[:, [0, 2, 3]])

# You can get elements based on conditions (advance indexing)
# get elements greater than 4 (then flatten the array)
print("elements > 4")
print(reshaped_seq[reshaped_seq > 4])

# |%%--%%| <McB6TIEk4T|J6rKgJEhZi>
r"""°°°
### Higher Dimensional Arrays
It is important to get comfortable with multidimensional arrays with dimension > 2.
In this case, we will refer each dimension using index notation
```
(d_0, d_1, d_2, ..., d_n)
```

Please make sure you understand how these work! You will be able to write elegant and efficient code with this!
°°°"""
# |%%--%%| <J6rKgJEhZi|6yYUj68atM>

# Reshape to a 3D array of shape (2, 2, 3)
reshaped_seq = seq.reshape((2, 2, 3))
print(reshaped_seq)

# Transpose an array. You can consider this as swapping axes
# Swap first and last axes
reshaped_seq = reshaped_seq.transpose(2, 1, 0)
print(reshaped_seq)

# Take first d_0
print(reshaped_seq[0])

# Take first d_1
print(reshaped_seq[:, 0])

# Take first d_2
print(reshaped_seq[..., 0])

# Take third d_0 and second d_2
print(reshaped_seq[2, :, 1])

# You can take elements based on conditions (advance indexing)
# Take elements greater than 4
print(reshaped_seq[reshaped_seq > 4])

# |%%--%%| <6yYUj68atM|A93c549O3n>
r"""°°°
## Math Operations
°°°"""
# |%%--%%| <A93c549O3n|9RuCdunO18>

a = np.arange(0, 10).reshape(5, 2)
b = np.arange(0, 1.0, 0.1).reshape(5, 2)

# Element-wise addition
print(a + b)

# Element-wise multiplication
print(a * b)

# Element-wise division
print(a / b)

# Element-wise exponential
print(a**b)

# Matrix multiplication
print(a @ b.T)
print(np.matmul(a, b.T))

# |%%--%%| <9RuCdunO18|00ugAMFxC8>
r"""°°°
### Higher Dimensional Arrays
Most operations are the same in higher dimensional arrays. But you might be curious about how we can perform matrix multiplcation (if we can).
°°°"""
# |%%--%%| <00ugAMFxC8|y9qYSzMjGx>

a = np.arange(0, 24).reshape(4, 2, 3)
b = np.arange(0, 2.4, 0.1).reshape(4, 2, 3)

# You can perform batch matrix multiplcation
# This treats the 3D arrays as d_0 2D arrays, and perform matrix multiplication for each i = 1, ..., d_0
print(a @ b.transpose(0, 2, 1))
print(
    np.matmul(a, b.transpose(0, 2, 1))
)  # the permutation of axes specifies how to transpose

# |%%--%%| <y9qYSzMjGx|E5uCnP8W7s>
r"""°°°
## Broadcasting

Broadcasting is a powerful mechanism that allows numpy to work with arrays of different shapes when performing arithmetic operations. Frequently we have a smaller array and a larger array, and we want to use the smaller array multiple times to perform some operation on the larger array.

For example, suppose that we want to add a constant vector to each row of a matrix. We could do it like this:
°°°"""
# |%%--%%| <E5uCnP8W7s|hkybjwlXHZ>

# We will add the vector v to each row of the matrix x,
# storing the result in the matrix y
x = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]])
v = np.array([1, 0, 1])
y = np.empty_like(x)  # Create an empty matrix with the same shape as x

# Add the vector v to each row of the matrix x with an explicit loop
for i in range(4):
    y[i, :] = x[i, :] + v

print(y)

# |%%--%%| <hkybjwlXHZ|s3gmDYbCj8>
r"""°°°
This works; however when the matrix `x` is very large, computing an explicit loop in Python could be slow. Note that adding the vector v to each row of the matrix `x` is equivalent to forming a matrix `vv` by stacking multiple copies of `v` vertically, then performing elementwise summation of `x` and `vv`. We could implement this approach like this:
°°°"""
# |%%--%%| <s3gmDYbCj8|1dmlMgor34>

vv = np.tile(v, (4, 1))  # Stack 4 copies of v on top of each other
print(vv)  # Prints "[[1 0 1]
#          [1 0 1]
#          [1 0 1]
#          [1 0 1]]"

y = x + vv  # Add x and vv elementwise
print(y)

# |%%--%%| <1dmlMgor34|1UZ5tJsdf7>
r"""°°°
Numpy broadcasting allows us to perform this computation without actually creating multiple copies of v. Consider this version, using broadcasting:
°°°"""
# |%%--%%| <1UZ5tJsdf7|5bH2lcv8Lm>

import numpy as np

# We will add the vector v to each row of the matrix x,
# storing the result in the matrix y
x = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]])
v = np.array([1, 0, 1])
y = x + v  # Add v to each row of x using broadcasting
print(y)

# |%%--%%| <5bH2lcv8Lm|JjWh5YKkYy>
r"""°°°
The line `y = x + v` works even though `x` has shape `(4, 3)` and `v` has shape `(3,)` due to broadcasting; this line works as if v actually had shape `(4, 3)`, where each row was a copy of `v`, and the sum was performed elementwise.

Broadcasting two arrays together follows these rules:

1. If the arrays do not have the same rank, prepend the shape of the lower rank array with 1s until both shapes have the same length.
2. The two arrays are said to be compatible in a dimension if they have the same size in the dimension, or if one of the arrays has size 1 in that dimension.
3. The arrays can be broadcast together if they are compatible in all dimensions.
4. After broadcasting, each array behaves as if it had shape equal to the elementwise maximum of shapes of the two input arrays.
5. In any dimension where one array had size 1 and the other array had size greater than 1, the first array behaves as if it were copied along that dimension

If this explanation does not make sense, try reading the explanation from the [documentation](http://docs.scipy.org/doc/numpy/user/basics.broadcasting.html) or this [explanation](http://wiki.scipy.org/EricsBroadcastingDoc).
°°°"""
# |%%--%%| <JjWh5YKkYy|Jj6TSazFtV>
r"""°°°
Here are some applications of broadcasting:
°°°"""
# |%%--%%| <Jj6TSazFtV|ARubX5Zpzf>

# Compute outer product of vectors
v = np.array([1, 2, 3])  # v has shape (3,)
w = np.array([4, 5])  # w has shape (2,)
# To compute an outer product, we first reshape v to be a column
# vector of shape (3, 1); we can then broadcast it against w to yield
# an output of shape (3, 2), which is the outer product of v and w:

print(np.reshape(v, (3, 1)) * w)

# |%%--%%| <ARubX5Zpzf|9UvgpHTErq>

# Add a vector to each row of a matrix
x = np.array([[1, 2, 3], [4, 5, 6]])
# x has shape (2, 3) and v has shape (3,) so they broadcast to (2, 3),
# giving the following matrix:

print(x + v)

# |%%--%%| <9UvgpHTErq|JZfUYm7cl4>

# Multiply a matrix by a constant:
# x has shape (2, 3). Numpy treats scalars as arrays of shape ();
# these can be broadcast together to shape (2, 3), producing the
# following array:
print(x * 2)

# |%%--%%| <JZfUYm7cl4|PXPT4xFHhL>
r"""°°°
## Some other Tricks
°°°"""
# |%%--%%| <PXPT4xFHhL|80m63j6r0X>

a = np.arange(10)
b = np.arange(20).reshape(2, 10, 1)

# Say you want to do matrix multiplcation between b and a,
# but clearly a is an axis short. We can "expand dimension" quickly
print(b @ a.reshape((1, 10)))
print(b @ a[None, ...])

# If you want to apply a vector of exponents onto a single scalar
a = 10
b = np.arange(3)
print(a**b)

# Create one-hot encoding
# Say you want a one-hot encoding such that vector is in R^5, and the fourth element is 1
print(np.eye(5)[3])

# |%%--%%| <80m63j6r0X|2mwVosLdf6>
r"""°°°
## Common types
Depending on the situation, you may prefer one type over the other. Here is the list of most commonly used types:
```
np.uint8
np.int32
np.int64
np.float32
np.float64
np.bool
```

Understanding which type to use based on the context is important as you deal with large datasets. Imagine a 84x84 RGB image (i.e. `shape=(84, 84, 3)`). Storing 10000 images in `np.float64` will take up approximately 1.577GB of memory, whereas `np.uint8` only takes up approximately 197MB.
°°°"""
# |%%--%%| <2mwVosLdf6|P8oNBWywQR>

# You can enforce the type of a numpy array
a = np.array([[1, 2, 3], [2, 3, 4]], np.float32)

print(a)
print(a.dtype)

# |%%--%%| <P8oNBWywQR|0KV2PLh5Th>
r"""°°°
## NaN and Inf
For different scenarios, you may encounter `nan` (Not a Number) and `inf` (Infinity) values.
`nan` usually occurs when your function input is not part of the function domain (e.g. log of a negative value).
`inf` usually occurs when your function computes a number that is too large (e.g. e^x).
°°°"""
# |%%--%%| <0KV2PLh5Th|LxVmtx5vh1>

print(np.log(-1))
print(np.array(0.0) / np.array(0.0))
print(np.exp(1000))

# |%%--%%| <LxVmtx5vh1|h3zuawAE0N>
r"""°°°
# Final Words
Read [here](https://numpy.org/doc/2.1/user/quickstart.html) for more tutorials! They are short and concise
°°°"""
# |%%--%%| <h3zuawAE0N|pOwA5gHix9>
