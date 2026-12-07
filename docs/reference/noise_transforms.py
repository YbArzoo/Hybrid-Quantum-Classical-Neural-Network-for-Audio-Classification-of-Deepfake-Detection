# noise_transforms.py
import numpy as np
from scipy import signal

def add_awgn(wav, snr_db):
    """
    Adds Additive White Gaussian Noise to a 1D numpy array 
    to achieve a specific Signal-to-Noise Ratio (SNR) in decibels.
    """
    # Calculate the power of the original signal
    sig_power = np.mean(wav ** 2)
    if sig_power == 0:
        return wav # Skip completely silent audio frames
        
    # Calculate the required noise power based on the target SNR
    snr_linear = 10.0 ** (snr_db / 10.0)
    noise_power = sig_power / snr_linear
    
    # Generate random Gaussian noise with the calculated power
    noise = np.random.normal(0, np.sqrt(noise_power), len(wav))
    
    # Add noise to the original signal
    noisy_wav = wav + noise
    
    return noisy_wav.astype(np.float32)

def add_synthetic_reverb(wav, sr, rt60=0.3):
    """
    Applies a synthetic room reverb using an exponentially decaying 
    white noise impulse response (IR).
    """
    # Create the time axis for the impulse response
    t = np.arange(0, int(sr * rt60)) / sr
    
    # Calculate the exponential decay envelope
    decay = np.exp(-t * (6.0 * np.log(10.0) / rt60))
    
    # Generate the dense reflections (white noise multiplied by decay)
    ir = np.random.normal(0, 1, len(t)) * decay
    
    # Apply the reverb via Fast Fourier Transform (FFT) convolution
    reverbed = signal.fftconvolve(wav, ir, mode='full')[:len(wav)]
    
    # Normalize the audio back to its original peak volume
    if np.max(np.abs(reverbed)) > 0:
        reverbed = reverbed * (np.max(np.abs(wav)) / np.max(np.abs(reverbed)))
        
    return reverbed.astype(np.float32)