import numpy as np
import cv2
import matplotlib.pyplot as plt

def gaussian_kernel(ksize=21, sigma=5.0):
    ax = np.arange(-(ksize // 2), ksize // 2 + 1, dtype=np.float32)
    xx, yy = np.meshgrid(ax, ax)
    k = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    k /= np.sum(k)
    return k.astype(np.float32)

def spatial_blur(img, kernel):
    
    return cv2.filter2D(img, -1, kernel, borderType=cv2.BORDER_CONSTANT)

def fourier_blur_match_spatial(img, kernel):
    """
    Linear convolution via FFT that matches cv2.filter2D with anchor at kernel center.
    Key trick:
      1) FFT2(img) * FFT2(kernel) on full conv size (P,Q)
      2) IFFT2 -> full conv output
      3) roll output by -(kh//2, kw//2) to align kernel center
      4) crop to same size as input
    """
    img = img.astype(np.float32)
    kernel = kernel.astype(np.float32)

    H, W = img.shape
    kh, kw = kernel.shape
    pad_y, pad_x = kh // 2, kw // 2

    # Full linear convolution size
    P = H + kh - 1
    Q = W + kw - 1

    F = np.fft.fft2(img, s=(P, Q))
    Hf = np.fft.fft2(kernel, s=(P, Q))

    full = np.fft.ifft2(F * Hf).real

    # Align kernel center 
    full = np.roll(np.roll(full, -pad_y, axis=0), -pad_x, axis=1)

    # Crop to SAME size
    out = full[:H, :W]
    return out.astype(np.float32)

def normalize01(x):
    x = x.astype(np.float32)
    mn, mx = x.min(), x.max()
    if mx - mn < 1e-12:
        return np.zeros_like(x)
    return (x - mn) / (mx - mn)

if __name__ == "__main__":
    img = np.zeros((256, 256), dtype=np.float32)
    cv2.rectangle(img, (40, 40), (210, 210), 1.0, thickness=-1)
    cv2.circle(img, (128, 128), 55, 0.0, thickness=-1)
    cv2.putText(img, "CV", (80, 140), cv2.FONT_HERSHEY_SIMPLEX, 2, 0.5, 3, cv2.LINE_AA)

    kernel = gaussian_kernel(ksize=21, sigma=5.0)

    blur_spatial = spatial_blur(img, kernel)
    blur_fourier = fourier_blur_match_spatial(img, kernel)

    diff = blur_spatial - blur_fourier
    mae = np.mean(np.abs(diff))
    max_abs = np.max(np.abs(diff))
    print("MAE:", mae)
    print("Max abs diff:", max_abs)

    # Display
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1); plt.title("Original"); plt.imshow(img, cmap="gray"); plt.axis("off")
    plt.subplot(1, 3, 2); plt.title("Blur (Spatial)"); plt.imshow(blur_spatial, cmap="gray"); plt.axis("off")
    plt.subplot(1, 3, 3); plt.title("Blur (Fourier)"); plt.imshow(blur_fourier, cmap="gray"); plt.axis("off")
    plt.tight_layout()
    plt.show()

    # Difference (absolute + normalized)
    plt.figure(figsize=(5, 4))
    plt.title("Abs Difference |Spatial - Fourier| (normalized)")
    plt.imshow(normalize01(np.abs(diff)), cmap="gray")
    plt.axis("off")
    plt.tight_layout()
    plt.show()
