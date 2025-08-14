import numpy as np
import cv2
import matplotlib.pyplot as plt

def gaussian_kernel(size, sigma=1.0):
    """Gera o kernel gaussiano 2D"""
    ax = np.linspace(-(size - 1) / 2., (size - 1) / 2., size)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-0.5 * (xx**2 + yy**2) / sigma**2)
    return kernel / kernel.sum()

def conv(i, w):
    img = i.astype(np.float32) if i.dtype != np.float32 else i.copy()
    img_h, img_w = img.shape
    kernel_h, kernel_w = w.shape
    pad_h = kernel_h // 2
    pad_w = kernel_w // 2
    
    output = np.zeros_like(img)
    padded_img = np.pad(img, ((pad_h, pad_h), (pad_w, pad_w)), mode='reflect')
    
    for y in range(img_h):
        for x in range(img_w):
            region = padded_img[y:y+kernel_h, x:x+kernel_w]
            output[y, x] = np.sum(region * w)
    
    return np.clip(output, 0, 255).astype(np.uint8)

def plot_kernel(w, title):
    plt.figure(figsize=(5,5))
    plt.imshow(w, cmap='gray')
    plt.colorbar()
    plt.title(title)
    plt.show()

def compare_results(original, my_result, cv2_result, title):
    plt.figure(figsize=(18, 6))
    
    plt.subplot(1, 3, 1)
    plt.imshow(original, cmap='gray')
    plt.title('Original')
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    plt.imshow(my_result, cmap='gray')
    plt.title(f'Implementação Manual\n{title}')
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    plt.imshow(cv2_result, cmap='gray')
    plt.title(f'OpenCV\n{title}')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()

def run_tests(image_path):
    """Casos de teste"""
    img = cv2.imread(image_path, 0)
    
    # 1) filtro passa-baixa (gaussiano) de dimensões 3x3
    kernel1 = gaussian_kernel(3, 1.0)
    plot_kernel(kernel1, 'Filtro Gaussiano 3x3 (σ=1.0)')
    manual1 = conv(img, kernel1)
    cv2_1 = cv2.GaussianBlur(img, (3, 3), 1.0)
    compare_results(img, manual1, cv2_1, 'Gaussiano 3x3 (σ=1.0)')
    
    # 2) filtro passa-baixa (gaussiano) de dimensões 7x7
    kernel2 = gaussian_kernel(7, 1.5)
    plot_kernel(kernel2, 'Filtro Gaussiano 7x7 (σ=1.5)')
    manual2 = conv(img, kernel2)
    cv2_2 = cv2.GaussianBlur(img, (7, 7), 1.5)
    compare_results(img, manual2, cv2_2, 'Gaussiano 7x7 (σ=1.5)')
    
    # filtro passa-baixa (gaussiano, com std com o dobro do teste anterior) de dimensões 7x7
    kernel3 = gaussian_kernel(7, 3.0)
    plot_kernel(kernel3, 'Filtro Gaussiano 7x7 (σ=3.0)')
    manual3 = conv(img, kernel3)
    cv2_3 = cv2.GaussianBlur(img, (7, 7), 3.0)
    compare_results(img, manual3, cv2_3, 'Gaussiano 7x7 (σ=3.0)')
    
    # filtro passa-baixa (gaussiano) de dimensões 11x11
    kernel4 = gaussian_kernel(11, 3.5)
    plot_kernel(kernel4, 'Filtro Gaussiano 11x11 (σ=3.5)')
    manual4 = conv(img, kernel4)
    cv2_4 = cv2.GaussianBlur(img, (11, 11), 3.5)
    compare_results(img, manual4, cv2_4, 'Gaussiano 11x11 (σ=3.5)')

    kernel4 = gaussian_kernel(11, 1.0)
    plot_kernel(kernel4, 'Filtro Gaussiano 11x11 (σ=1.0)')
    manual4 = conv(img, kernel4)
    cv2_4 = cv2.GaussianBlur(img, (11, 11), 1.0)
    compare_results(img, manual4, cv2_4, 'Gaussiano 11x11 (σ=1.0)')

if __name__ == "__main__":
    run_tests('imagens/img2.png')