import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

class Visualizer:
    CLASS_TO_INT = {'R': 0, 'G': 1, 'B': 2, 'P':3}

    PALETTE = ['#e74c3c', '#2ecc71', '#3498db', '#9b59b6']

    @classmethod
    def plot_points(cls, points: list, title: str = "2D priestor - body", point_size: int=60, show_edges: bool = True):
        plt.figure(figsize=(8, 8))
        plt.title(title, fontsize=14, fontweight='bold')

        grouped = { 
                'R': ([], []),
                'G': ([], []),
                'B': ([], []),
                'P': ([], [])
                }
        
        for p in points:
            grouped[p.label][0].append(p.x)
            grouped[p.label][1].append(p.y)

        edge = 'black' if show_edges else 'none'

        for label, (xs, ys) in grouped.items():
            if xs:
                color_idx = cls.CLASS_TO_INT[label]
                plt.scatter(
                    xs, ys,
                    c = cls.PALETTE[color_idx],
                    label=f"Trieda {label} ({len(xs)})",
                    s=point_size,
                    edgecolors=edge,
                    linewidth=1.0,
                    alpha=0.85
                )
        plt.xlim(-5000, 5000)
        plt.ylim(-5000, 5000)
        plt.axhline(0, color='gray', linestyle='--', linewidth=0.8)
        plt.axvline(0, color='gray', linestyle='--', linewidth=0.8)
        plt.grid(True, linestyle=':', alpha=0.5)
        plt.legend(loc='upper right')
        plt.xlabel("X")
        plt.ylabel("Y")
        plt.show()

    @classmethod
    def compute_surface_grid(cls, classifier, k: int, resolution: int = 250):
        xs = np.linspace(-5000, 5000, resolution, dtype=int)
        ys = np.linspace(5000, -5000, resolution, dtype=int)

        grid = np.zeros((resolution, resolution), dtype=int)
        for row, y in enumerate(ys):
            for col, x in enumerate(xs):
                pred = classifier.predict_only(int(x), int(y), k)
                grid[row, col] = cls.CLASS_TO_INT[pred]
        return grid

    @classmethod
    def plot_all_surfaces(cls, surfaces: dict, accuracies: dict):
        cmap = ListedColormap(cls.PALETTE)
        fig, axes = plt.subplots(2, 2, figsize=(10, 10))

        for ax, k in zip(axes.flat, [1, 3, 7, 15]):
            ax.imshow(
                surfaces[k],
                cmap=cmap,
                extent=[-5000, 5000, -5000, 5000],
                vmin=0,
                vmax=3,
            )
            ax.set_title(
                f"k = {k} (uspesnost: {accuracies[k]:.2f}%)",
                fontsize=12,
                fontweight='bold',
            )
            ax.set_xlabel("X")
            ax.set_ylabel("Y")
            ax.axhline(0, color='black', linestyle=':', linewidth=0.8)
            ax.axvline(0, color='black', linestyle=':', linewidth=0.8)

        plt.tight_layout()
        plt.savefig("vysledky_2d_plochy.png", dpi=200)
        plt.show()