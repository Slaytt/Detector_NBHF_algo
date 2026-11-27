"""chunk threshold and detection loop on one channel."""

import numpy as np
import math

#x is senal1Hf in octave, ddof equal to calculus with n-1 (octave)
def chunkThreshold(x, coefUmbral):
    ecart_type = np.std(x, ddof = 1)
    return ecart_type * coefUmbral

def windowBounds(ix, sampleRate,n):
    half = sampleRate // 2000
    start = ix -(half - 1)
    stop = ix + half + 1

    #if detection start at the beginning of the trozo
    start =  max(start,0)
    stop = min(stop,n)

    return start, stop

def clickSpectrum(window):
    return np.abs(np.fft.fft(window))

def clickDate(chunkIndex, ix, sampleRate, chunkDuration):
    date_click = (chunkIndex - 1) * chunkDuration + (ix + 1) / sampleRate
    return date_click

#split clickEnergie with two other func to calcul just 1 time the spectrum
def bandLevels(spectre, f1clic, f2clic, f1, f2):
    f1clic = f1clic // 1000
    f2clic = f2clic // 1000
    f1 = f1 // 1000
    f2 = f2 // 1000

    slice = spectre[f1clic-1 : f2clic].mean()
    slice2 = spectre[f1-1 : f2].mean()

    return slice, slice2

# while octave loop -> for loop over peaks (descending amplitude); returns indices of accepted clicks
def detectChannel(senal, senalHF, umbral, sampleRate, *, seuil, tMinimo, f1clic, f2clic, f1, f2):
    n = len(senal)
    zero = math.floor(tMinimo * sampleRate)
    clicks = []

    #new var for loop (for), replace max func
    idx = np.flatnonzero(senalHF > umbral)
    idx = idx[np.argsort(-senalHF[idx], kind="stable")]
    dead = np.zeros(n, dtype=bool)

    for ix in idx:
        ix = int(ix)
        if dead[ix]:    #si le pic est déjà passé on le skip et on passe au suivant (tour de boucle suivant) en gardant le +_ 1ms
            continue
        start, stop = windowBounds(ix, sampleRate, n)
        spectre = clickSpectrum(senal[start:stop])
        eClic, eBande = bandLevels(spectre, f1clic, f2clic, f1, f2)
        if eClic > seuil * eBande:
            clicks.append(ix)
        dead[max(0, ix - zero) : min(n, ix + zero + 1)] = True

    return clicks

