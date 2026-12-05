import numpy as np
from scipy.interpolate import BSpline
G,k,lo,hi=5,3,-3.0,3.0
h=(hi-lo)/G
grid=(np.arange(-k,G+k+1)*h+lo)            # G+2k+1 points
def bases(x,grid,k):
    x=x[:,None]
    b=((x>=grid[:-1])&(x<grid[1:])).astype(float)
    for p in range(1,k+1):
        b=(x-grid[:-(p+1)])/(grid[p:-1]-grid[:-(p+1)])*b[:,:-1]+(grid[p+1:]-x)/(grid[p+1:]-grid[1:-p])*b[:,1:]
    return b
x=np.random.default_rng(0).uniform(lo,hi,2000); x[0]=lo; x[1]=hi
B=bases(x,grid,k)
print('shape',B.shape,'expected',(2000,G+k))
print('partition of unity max err',np.abs(B.sum(1)-1).max())
c=np.random.default_rng(1).normal(size=G+k)
print('scipy max err',np.abs(B@c-BSpline(grid,c,k,extrapolate=False)(x)).max())
