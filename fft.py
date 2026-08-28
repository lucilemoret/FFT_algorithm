import numpy as np
import matplotlib.pyplot as plt
import math

fs = 5000  # Sampling frequency (Hz)
N = 2**12 # Number of sampling
t = np.arange(N) / fs
# C4 = 261,63 Hz, F4 = 349,23 Hz, A4 = 440 Hz
signal = np.sin(2 * np.pi * 440 * t) + np.sin(2 * np.pi *  261.63 * t) + np.sin(2 * np.pi *  349.23 * t)
           
def get_FFT_Input(S):

    if len(S) <= 1: 
        return S
    
    Even = S[0::2]
    Odd = S[1::2]

    Even = get_FFT_Input(Even)
    Odd = get_FFT_Input(Odd)

    return Even + Odd

def Butterfly(X0, X1, W):
    return X0 + X1 * W, X0 - X1 * W

def FFT(Mem):

    N = len(Mem)

    stage_max = int(math.log2(N)) # nombre de stages
    print("Stage max")
    print(stage_max)

    Mem = get_FFT_Input(list(Mem)) # reoganisation des bits

    for stage in range(stage_max):

        group_size = 2 ** (stage + 1)
        half = group_size // 2

        W_stage = np.exp(-2j * np.pi / group_size)

        for k in range(0, N, group_size): 
            W = 1

            for j in range(half):

                a = k + j
                b = k + j + half

                Mem[a], Mem[b] = Butterfly(
                    Mem[a],
                    Mem[b],
                    W
                )

                W *= W_stage

    return np.array(Mem)



# 2. Compute the FFT
fft_output = np.fft.fft(signal)
frequencies = np.fft.fftfreq(len(signal), 1/fs)

fft_output2 = FFT(signal)

# 3. Get single-sided spectrum (frequencies >= 0)
magnitude = np.abs(fft_output) / len(signal)  # Normalize amplitude
positive_mask = frequencies >= 0

magnitude2 = np.abs(fft_output2) / len(signal)


# 4. Plot the results
plt.figure(1)
plt.plot(frequencies[positive_mask], magnitude[positive_mask] * 2)  # *2 for single-sided
plt.title("Frequency Spectrum (NumPy FFT)")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Amplitude")

plt.figure(2)
plt.plot(frequencies[positive_mask], magnitude2[positive_mask]) 
plt.title("Frequency Spectrum (python coded FFT)")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Amplitude")
plt.grid()
plt.show()

