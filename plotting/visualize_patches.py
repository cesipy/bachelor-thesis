import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import random

def visualize_patches(image_path, patch_size=16, num_random_patches=5):
    # Load and resize image (standard ViT size 224x224)
    img = Image.open(image_path).resize((224, 224))
    img_arr = np.array(img)

    H, W, C = img_arr.shape

    # Create figure with 3 columns: Original, Grid, Patches
    # width_ratios: Original and Grid are main (1), Patches column is thinner (0.4)
    fig = plt.figure(figsize=(14, 5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.4])

    # 1. Show Original Image
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(img)
    ax1.set_title("Original Image (224x224)")
    ax1.axis('off')

    # 2. Show Patches Grid
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(img)
    ax2.set_title(f"ViT Input: {H//patch_size}x{W//patch_size} Patches (Size {patch_size})")
    ax2.axis('off')

    # Draw grid lines
    for i in range(0, H, patch_size):
        ax2.axhline(i, color='white', linewidth=1, alpha=0.5)
    for j in range(0, W, patch_size):
        ax2.axvline(j, color='white', linewidth=1, alpha=0.5)

    # 3. Random Individual Patches
    # Create a sub-grid in the 3rd column for stacking patches vertically
    gs_patches = gs[0, 2].subgridspec(num_random_patches, 1, hspace=0.5)

    # Use a fixed seed for consistent visualization
    rng = np.random.default_rng(42)

    for i in range(num_random_patches):
        # Pick random row/col index
        r = rng.integers(0, H // patch_size)
        c = rng.integers(0, W // patch_size)

        # Extract patch
        patch = img_arr[r*patch_size:(r+1)*patch_size,
                        c*patch_size:(c+1)*patch_size]

        # Plot patch
        ax_p = fig.add_subplot(gs_patches[i, 0])
        ax_p.imshow(patch)
        ax_p.set_title(f"Patch ({r},{c})", fontsize=9)
        ax_p.axis('off')

        # Highlight the selected patch on the middle grid for context
        rect = plt.Rectangle((c*patch_size, r*patch_size), patch_size, patch_size,
                             linewidth=1.5, edgecolor='red', facecolor='none')
        ax2.add_patch(rect)

    # Adjust layout to prevent title cropping
    plt.tight_layout()
    plt.show()

# Run with your image
visualize_patches("24165.png")