# Day 2: Build a Linear Regression Model | Part 1/2

### A beginner-friendly walkthrough of building a linear regression model using Python.

**Welcome to Day 2 of our Machine Learning Journal.**

Have you ever wondered how a computer predicts numbers and draws a best-fit line for different inputs? In today’s reading, you will learn the intuition behind linear regression and build your first regression model using Python.

>“You might still be confused about regression after reading this blog, but you will be confused at a much deeper level.”

A little bit of preparations if you did like to try to build the regression model yourself:
- A code editor (e.g., Visual Studio Code)
- Python (Download from here URL: https://www.python.org/downloads/)
- Python Modules: Numpy, Matplotlib
**Note**: install the Python libraries with: `pip install [module]` in your terminal to install Python modules
Example: `pip install numpy`.

***Let's dive in now.*** 😄

In Processing…



Python Code:
```
# Import a library for scientific computing
# use `pip install [module]`
import numpy as np
import matplotlib.pyplot as plt
# plt.style.use('./deeplearning.mplstyle')

# x_train is the input variable (size in 1000 square feet)
# y_train is the target (price in 1000s of dollars)
x_train = np.array([1.0, 2.0])
y_train = np.array([300.0, 500.0])
print(f"x_train = {x_train}")
print(f"y_train = {y_train}")
# output:
# x_train = [1. 2.]
# y_train = [300. 500.]


# m is the number of training examples
# .shape property tells you how data are constructed.
print(f"x_train.shape: {x_train.shape}")
m = x_train.shape[0]
print(f"Number of training examples is: {m}")
# output:
# x_train.shape: (2,)
# Number of training examples is: 2

# len() can also tells the number of training examples
# m is the number of training examples
m = len(x_train)
print(f"Number of training examples is: {m}")

i = 1 # Change this to 1 to see (x^1, y^1)

x_i = x_train[i]
y_i = y_train[i]
print(f"(x^({i}), y^({i})) = ({x_i}, {y_i})")


# Plot the data points
# more options for marker: 'h' hexagon, '*' star, '+' plus sign.
# more options for color(c): 'k' black, 'g' green, 'y' yellow.
plt.scatter(x_train, y_train, marker='x', c='r')
# Set the title
plt.title("Housing Prices")
# Set the y-axis label
plt.ylabel('Price (in 1000s of dollars)')
# Set the x-axis label
plt.xlabel('Size (1000 sqft)')
plt.show()

# set up new parameters
w = 100
b = 100
print(f"w: {w}")
print(f"b: {b}")

# np.zero(n) will return a one-dimensional numpy array with n entries
def compute_model_output(x, w, b):
    """
    Computes the prediction of a linear model
    Args:
      x (ndarray (m,)): Data, m examples 
      w,b (scalar)    : model parameters  
    Returns
      f_wb (ndarray (m,)): model prediction
    """
    m = x.shape[0]
    f_wb = np.zeros(m) # 
    for i in range(m):
        f_wb[i] = w * x[i] + b
        
    return f_wb
# formula used : f_wb = w * x[i] + b

tmp_f_wb = compute_model_output(x_train, w, b,)

# print(tmp_f_wb)
# Plot our model prediction
plt.plot(x_train, tmp_f_wb, c='b',label='Our Prediction')

# Plot the data points
plt.scatter(x_train, y_train, marker='x', c='r',label='Actual Values')

# Set the title
plt.title("Housing Prices")
# Set the y-axis label
plt.ylabel('Price (in 1000s of dollars)')
# Set the x-axis label
plt.xlabel('Size (1000 sqft)')
plt.legend() # place a visual guide(display the labels)
plt.show()

w = 200                         
b = 100    
x_i = 1.2
cost_1200sqft = w * x_i + b    

print(f"${cost_1200sqft:.0f} thousand dollars")
```

Congratulations. You made it all the way here.

Credits
- Tech-FireFish, Contributor, Profile [URL](https://github.com/Tech-FireFish)
- Machine Learning Specialization instructed by Andrew Ng, Geoff Ladwig, Eddy Shyu, and Aarti Bagul on Coursera platform, 2012, [URL](https://www.coursera.org/specializations/machine-learning-introduction).

