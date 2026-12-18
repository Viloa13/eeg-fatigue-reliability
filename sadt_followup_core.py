import numpy as np
def shifted(y,p,cls):
    def corr(a,b):
        return np.fft.irfft(np.fft.rfft(b)*np.fft.rfft(a).conj(),n=len(a))
    if cls:
        return sum(2*np.rint(corr(y==c,p==c))/max(1,(y==c).sum()+(p==c).sum())/3 for c in range(3))
    return -np.sqrt(np.maximum(0,(y@y+p@p-2*corr(y,p))/len(y)))

