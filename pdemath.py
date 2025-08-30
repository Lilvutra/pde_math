import numpy as np

# Construct the coefficient matrix
A = np.array([[1, 1, 1, 1, 1],
              [1, -2, 0, 2, 1]])

# Construct the right-hand side vector
b = np.array([0, 0])

# Calculate the pseudoinverse of A
A_inv = np.linalg.pinv(A)

# Calculate the coefficients
coefficients = A_inv @ b

# Print the coefficients
print(coefficients)