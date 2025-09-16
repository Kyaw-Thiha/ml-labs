r"""°°°
All the libraries that this notebook needs
°°°"""
# |%%--%%| <rqkielL78w|Zx19K1UM65>

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
import plotly.graph_objects as go  # plotly requires IDE to support WebGL to render image, this notebook works in Google Colab and VSCode
from plotly.subplots import make_subplots
import pprint

# |%%--%%| <Zx19K1UM65|ewodZ3vHdO>
r"""°°°
# Output text to screen
## `print` with `f-string`, the fancier output format
See [fancier output format documentation](https://docs.python.org/3/tutorial/inputoutput.html) for details
°°°"""
# |%%--%%| <ewodZ3vHdO|2hVzwISolI>

x = 10.0
y = 45
y_pred = 45.1234
print(f"The training example point is ({x}, {y})")
print(f"The predicted y is {y_pred: .4f}.")

# |%%--%%| <2hVzwISolI|7zCK1GxVIA>
r"""°°°
## `pprint`: Data pretty print
The [`pprint` module](https://docs.python.org/3/library/pprint.html) pretty prints python objects.
°°°"""
# |%%--%%| <7zCK1GxVIA|hdZFfQz6WZ>

import numpy as np
import pprint

x_vec = np.array([1.2, 3.4, 5.6])
A = np.eye(3, dtype=int)
print(x_vec)
pprint.pprint(x_vec)
print(A)
pprint.pprint(A)

# |%%--%%| <hdZFfQz6WZ|ZVOgxjxKu4>
r"""°°°
# Generating Plots
The [`matplotlib` module](https://matplotlib.org/stable/index.html) is used for generating plots. It is frequently used in Machine learning.
°°°"""
# |%%--%%| <ZVOgxjxKu4|5MMM0ywFPo>
r"""°°°
## Use the subplots module
Here are some frequently used references:
- [Pyplot subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html)
- [Pyplot Axes](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.axes.html#matplotlib.pyplot.axes)
- [Color code](https://matplotlib.org/stable/users/explain/colors/colors.html)
°°°"""
# |%%--%%| <5MMM0ywFPo|z7A3jRG347>

# import numpy as np # if already doen before, then no need to repeat the line, put it here for completeness
# %matplotlib inline
# %matplotlib widget
import matplotlib.pyplot as plt

plt.clf()  # clear the current figure
fig, ax = plt.subplots(1, 2, figsize=(10, 5))  # two subplots, one row, two columns
w = 2.5
b = 1.0
x = np.arange(1, 4)
y = w * x + b

ax[0].scatter(
    x, y, marker="+", color="g"
)  # marker, color are optional arguments, you can omit them to take default values
ax[1].plot(x, y, color="r")  # color is an optional argument, default value is blue


# |%%--%%| <z7A3jRG347|IPw0zRUKCH>
r"""°°°
Let's plot a black line on top of the scattor plot points and redisplay the figure.
°°°"""
# |%%--%%| <IPw0zRUKCH|CORXWp0VLm>

ax[0].plot(x, y, color="k")
fig

# |%%--%%| <CORXWp0VLm|mQj6PTPnhg>
r"""°°°
Let's add labels to axies, set ticks to the plot and then redisplay the figure
°°°"""
# |%%--%%| <mQj6PTPnhg|FE1SFZyUNL>

for i in range(2):
    ax[i].set_xlabel("Input")
    ax[i].set_ylabel("Output")
    ax[i].set_title(f"Plot {i + 1}")
fig

# |%%--%%| <FE1SFZyUNL|zwirSmZYeE>
r"""°°°
The figure object `fig` is like the canvas for us to do the plot, we may change its size.
°°°"""
# |%%--%%| <zwirSmZYeE|48Q00McyNs>

fig.set_size_inches(8, 4)
fig

# |%%--%%| <48Q00McyNs|k2UnOmTE0C>
r"""°°°
### Save the plot
°°°"""
# |%%--%%| <k2UnOmTE0C|uN8Ez4sTqz>

fig.savefig("line.png", dpi=300)
fig.savefig("line.pdf", dpi=400)

# |%%--%%| <uN8Ez4sTqz|RlGbAKBCJd>
r"""°°°
## 3D plot of 2-D quadratic functions
°°°"""
# |%%--%%| <RlGbAKBCJd|M31dVVQCXE>
r"""°°°
For simple 3D surface plot, `matplotlib` is sufficient. Use `%matplot widget` in VSCode or `%matplot notebook` in Jupyter Notebook to make the plot interactive. You could change the plot to static image by changing its presentation. The overflow button (the three dots) in the output cell (upper left corner) gives you different presentation choices.
°°°"""
# |%%--%%| <M31dVVQCXE|PmUY9Adri9>

# %matplotlib widget
x = np.arange(-5, 5.2, 0.2)[:, None]
y = x
n = x.shape[0]
xy_grids = np.hstack((x, y))
X, Y = np.meshgrid(x, y)

Z1 = X**2 + Y**2
Z2 = X**2 + 2 * Y**2 + 0.5 * X * Y + 0.5 * X + 0.9 * Y + 1
fig, ax = plt.subplots(1, 2, subplot_kw={"projection": "3d"}, figsize=(10, 5))
surf1 = ax[0].plot_surface(X, Y, Z1, cmap=cm.rainbow, linewidth=0, antialiased=False)
fig.colorbar(surf1, ax=ax[0], shrink=0.5, aspect=30, pad=0.1)
ax[0].set_title("Z1 = X^2 + Y^2")
surf2 = ax[1].plot_surface(X, Y, Z2, cmap=cm.rainbow, linewidth=0, antialiased=False)
fig.colorbar(surf2, ax=ax[1], shrink=0.5, aspect=30, pad=0.1)
ax[1].set_title("Z2 = X^2 + 2Y^2 + 0.5XY + 0.5X + 0.9Y + 1")

# |%%--%%| <PmUY9Adri9|UcJIw6jcLK>
r"""°°°

For a more interactive and visually appealing plot, plotly is the one. You will need to install the plotly module. 
°°°"""
# |%%--%%| <UcJIw6jcLK|TFYnQqAyWv>

import plotly.graph_objects as go

x = np.arange(-5, 5.2, 0.2)[:, None]
y = x
X, Y = np.meshgrid(x, y)

Z1 = X**2 + Y**2
Z2 = X**2 + 2 * Y**2 + 0.5 * X * Y + 0.5 * X + 0.9 * Y + 1

fig = go.Figure(data=go.Surface(z=Z1, x=X, y=Y, colorscale="Rainbow"))
fig.update_layout(
    title="Z1 = X^2 + Y^2",
    scene=dict(xaxis_title="X", yaxis_title="Y", zaxis_title="Z1"),
    height=600,
    width=1200,
)
fig.show()

# |%%--%%| <TFYnQqAyWv|PIZO2JAHcd>

fig2 = go.Figure(data=go.Surface(z=Z2, x=X, y=Y, colorscale="Rainbow"))
fig2.update_layout(
    title="Z2 = X^2 + 2Y^2 + 0.5XY + 0.5X + 0.9Y + 1",
    scene=dict(xaxis_title="X", yaxis_title="Y", zaxis_title="Z2"),
    height=600,
    width=1200,
)
fig2.show()

# |%%--%%| <PIZO2JAHcd|BWM13DSOR4>
r"""°°°
The subplots in plotly is slightly different from matplotlib
°°°"""
# |%%--%%| <BWM13DSOR4|2T9R5bVoQt>

import plotly.graph_objects as go
from plotly.subplots import make_subplots

x = np.arange(-5, 5.2, 0.2)[:, None]
y = x
X, Y = np.meshgrid(x, y)

Z1 = X**2 + Y**2
Z2 = X**2 + 2 * Y**2 + 0.5 * X * Y + 0.5 * X + 0.9 * Y + 1

# Create a subplot layout (1 row, 2 columns) for 3D surfaces
fig = make_subplots(
    rows=1,
    cols=2,
    specs=[[{"type": "surface"}, {"type": "surface"}]],  # Specify 3D surface subplots
    subplot_titles=["Z1 = X^2 + Y^2", "Z2 = X^2 + 2Y^2 + 0.5XY + 0.5X + 0.9Y + 1"],
)

# Add the first surface plot (Z1)
fig.add_trace(
    go.Surface(
        z=Z1,
        x=x.flatten(),
        y=y.flatten(),
        colorscale="Rainbow",
        colorbar=dict(title="Z1", x=0.45),
    ),
    row=1,
    col=1,
)

# Add the second surface plot (Z2)
fig.add_trace(
    go.Surface(
        z=Z2,
        x=x.flatten(),
        y=y.flatten(),
        colorscale="Rainbow",
        colorbar=dict(title="Z2", x=1),
    ),
    row=1,
    col=2,
)

# Update the layout
fig.update_layout(title="3D Surface Plots of Z1 and Z2", height=600, width=1200)

# Show the figure
fig.show()


# |%%--%%| <2T9R5bVoQt|y85vYEmx1n>
r"""°°°
## Contour Plot
°°°"""
# |%%--%%| <y85vYEmx1n|gZsp0lB13P>

fig, ax = plt.subplots(1, 2, figsize=(10, 5))

# Plot the first contour
contour1 = ax[0].contour(X, Y, Z1, levels=20, cmap="rainbow")
ax[0].set_title("Contour Plot of Z1")
ax[0].set_xlabel("X")
ax[0].set_ylabel("Y")

# Add color bar for the first contour
fig.colorbar(contour1, ax=ax[0], shrink=0.8, aspect=30)

# Plot the second contour
contour2 = ax[1].contour(X, Y, Z2, levels=20, cmap="rainbow")
ax[1].set_title("Contour Plot of Z2")
ax[1].set_xlabel("X")
ax[1].set_ylabel("Y")

# Add color bar for the second contour
fig.colorbar(contour2, ax=ax[1], shrink=0.8, aspect=30)

# Adjust layout for better spacing
plt.tight_layout()

# Display the plots
plt.show()
