import sys
import numpy as np
import matplotlib 
import cv2 
import matplotlib.pyplot as plt 
import math 
from scipy import signal
from scipy import ndimage


#create the color ruler 
"""theta = np.linspace(0, 2 * np.pi, 100)

r, t = np.meshgrid(np.linspace(0, 1, 100), theta)

x = r * np.cos(t)
y = r * np.sin(t)

hue = np.degrees(t) / 360.0

fig, ax = plt.subplots(figsize=(6, 6))

ax.pcolormesh(x, y, hue, cmap='hsv')

ax.set_aspect('equal')
ax.axis('off')

plt.show()"""

#load the image 
im1 = cv2.imread('58168_003392_Endzone.mp4_0016.jpg', 0)
im2 = cv2.imread('58168_003392_Endzone.mp4_0017.jpg', 0)
cv2.imshow('', im1)
cv2.imshow('', im2)

print(im1.dtype)
print(im2.dtype)
plt.imshow(im1, cmap ='gray')
plt.imshow(im2, cmap ='gray')


#calculate gradients along x axis aka motion vector x
filter_x = np.transpose(np.ones((3,3)))
f_x1 = signal.convolve2d(im1, filter_x, mode = 'same')
f_x2 = signal.convolve2d(im2, filter_x, mode = 'same')

print(f_x1)
print(f_x2)

flow = cv2.calcOpticalFlowFarneback(im1, im2, None, 0.5, 3, 15, 3, 5, 1.2, 0)

print(flow)

print(sys.version)
