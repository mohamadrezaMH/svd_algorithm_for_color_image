import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os

def compute_svd(A, tol=1e-10):
    m, n = A.shape
    k = min(m, n)
    
    # Compute A^T A
    ATA = A.T @ A
    
    # Compute eigenvalues and eigenvectors
    eigenvalues, eigenvectors = np.linalg.eigh(ATA)
    
    # Sort in descending order
    idx = eigenvalues.argsort()[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    
    # Compute singular values
    s = np.sqrt(np.abs(eigenvalues))[:k]
    
    # Compute Vt
    Vt = eigenvectors.T
    
    # Compute U
    U = np.zeros((m, m))
    r = np.sum(s > tol)
    
    for i in range(r):
        U[:, i] = A @ Vt[i, :] / s[i]
    
    for j in range(r, m):
        vec = np.random.randn(m)
        for i in range(j):
            vec = vec - np.dot(U[:, i], vec) * U[:, i]
        vec = vec / np.linalg.norm(vec)
        U[:, j] = vec
    
    return U, s, Vt

def reconstruct_matrix(U, s, Vt, k):
    k = min(k, len(s))
    return U[:, :k] @ np.diag(s[:k]) @ Vt[:k, :]

def load_color_image(image_path, max_size=256):
    img = Image.open(image_path)
    
    # Resize if too large
    if max(img.size) > max_size:
        scale = max_size / max(img.size)
        new_size = (int(img.width * scale), int(img.height * scale))
        img = img.resize(new_size)
    
    img_array = np.array(img, dtype=np.float64) / 255.0
    return img_array

def compress_color_image(image_array, k_values):
    # Split into RGB channels
    r_channel = image_array[:, :, 0]
    g_channel = image_array[:, :, 1]
    b_channel = image_array[:, :, 2]
    
    channels = [r_channel, g_channel, b_channel]
    compressed_channels = {k: [] for k in k_values}
    
    # Storage savings calculation
    m, n, _ = image_array.shape
    original_size = m * n * 3  # 3 channels
    
    # Process each channel separately
    for channel in channels:
        U, s, Vt = compute_svd(channel)
        
        for k in k_values:
            if k > len(s):
                k_use = len(s)
            else:
                k_use = k
                
            compressed = reconstruct_matrix(U, s, Vt, k_use)
            compressed = np.clip(compressed, 0, 1)
            compressed_channels[k].append(compressed)
    
    # Combine channels and calculate savings
    results = {}
    for k in k_values:
        compressed_image = np.stack(compressed_channels[k], axis=-1)
        
        # Calculate storage requirements
        compressed_size = k * (m + n + 1) * 3  # 3 channels
        savings = (1 - compressed_size / original_size) * 100
        
        results[k] = {
            'image': compressed_image,
            'savings': savings,
            'storage': compressed_size
        }
    
    return results

def save_results(original, results, save_dir="color_compression_results"):
    os.makedirs(save_dir, exist_ok=True)
    
    # Save original image
    plt.imsave(os.path.join(save_dir, "original.jpg"), original)
    
    # Save compressed images
    for k, data in results.items():
        plt.imsave(os.path.join(save_dir, f"compressed_k_{k}.jpg"), data['image'])
        
        # Print savings information
        print(f"k = {k}:")
        print(f"  Storage required: {data['storage']} elements")
        print(f"  Memory savings: {data['savings']:.2f}%")
        print("-" * 50)

def run_color_compression(image_path, k_values=None, max_size=256):
    if k_values is None:
        k_values = [10, 20, 40, 80, 160]
    
    # Load color image
    img_array = load_color_image(image_path, max_size)
    print(f"Image loaded: {img_array.shape[0]}x{img_array.shape[1]}")
    
    # Compress image
    results = compress_color_image(img_array, k_values)
    
    # Save results
    save_results(img_array, results)
    
    # Display images
    plt.figure(figsize=(15, 8))
    
    # Original image
    plt.subplot(2, 3, 1)
    plt.imshow(img_array)
    plt.title('Original Image')
    plt.axis('off')
    
    # Compressed images
    for i, k in enumerate(k_values, 2):
        plt.subplot(2, 3, i)
        plt.imshow(results[k]['image'])
        plt.title(f'k = {k}\nSavings: {results[k]["savings"]:.1f}%')
        plt.axis('off')
    
    plt.tight_layout()
    plt.savefig(os.path.join("color_compression_results", "comparison.jpg"))
    plt.show()

# Run the compression
if __name__ == "__main__":
    image_path = "C:/Users/ASUS\Desktop/lasttttttttt_exercise/que-visitar-en-barcelona-1.jpg"
    k_values = [10, 20, 40, 80, 160]  
    
    run_color_compression(image_path, k_values, max_size=256)