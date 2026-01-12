import matplotlib.pyplot as plt
import pandas as pd

# File paths
files = {
    'Parker': 'Parker_2d25um_grayscale_png_tsne_results.txt',
    'Leopard': 'Leopard_2d25um_grayscale_png_tsne_results.txt',
    'Kirby': 'Kirby_2d25um_grayscale_png_tsne_results.txt'
}

# Colors for each keyword
colors = {
    'Parker': 'red',
    'Leopard': 'green',
    'Kirby': 'blue'
}

# Plotting
plt.figure(figsize=(10, 8))
for keyword, file_path in files.items():
    data = pd.read_csv(file_path, sep=' ', header=None, names=['Index', 'TSNE-1', 'TSNE-2'])
    plt.scatter(data['TSNE-1'], data['TSNE-2'], c=colors[keyword], label=keyword, alpha=0.5)

plt.title('t-SNE Visualization of Grayscale Images')
plt.xlabel('t-SNE Dimension 1')
plt.ylabel('t-SNE Dimension 2')
plt.legend()
plt.grid(True)
plt.savefig('test.png', format='png', dpi=300)  # High resolution saving
plt.close()  # Close the plot to free memory
