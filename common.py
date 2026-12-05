
import numpy as np
import librosa

SR = 16000                     
WIN = SR                        
N_FFT = 512
HOP = 256
N_MELS = 40
FMIN, FMAX = 50, 8000
DB_MIN, DB_MAX = -100.0, 40.0   
N_FRAMES = 1 + (WIN - N_FFT) // HOP   # 61

_MEL_FB = librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=N_MELS,
                              fmin=FMIN, fmax=FMAX).astype(np.float32)  
_HANN = np.hanning(N_FFT).astype(np.float32)
_IDX = np.arange(N_FRAMES)[:, None] * HOP + np.arange(N_FFT)[None, :]


def logmel(y):
    """1 s of mono audio in [-1, 1] -> (N_FRAMES, N_MELS) float32 in [0, 1]."""
    y = np.asarray(y, dtype=np.float32)
    if len(y) < WIN:
        y = np.pad(y, (0, WIN - len(y)))
    y = y[:WIN]
    frames = y[_IDX] * _HANN                         
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2  
    mel = power @ _MEL_FB.T                          
    db = 10.0 * np.log10(mel + 1e-10)
    db = np.clip(db, DB_MIN, DB_MAX)
    return ((db - DB_MIN) / (DB_MAX - DB_MIN)).astype(np.float32)
