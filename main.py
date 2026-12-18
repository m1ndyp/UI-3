import time
from DatasetGenerator import DatasetGenerator
from KNNClassifier import KNNClassifier
from Visualizer import Visualizer


def main():
    print("Generujem pociatocne body a 40 000 testovacich bodov...")
    gen = DatasetGenerator()
    initial_points = gen.get_initial_points()
    dataset = gen.generate_dataset(points_per_class=10000)

    k_values = [1, 3, 7, 15]
    accuracies = {}
    surfaces = {}

    for k in k_values:
        print(f"\n--- Experiment k = {k} ---")
        knn = KNNClassifier(initial_points)

        correct = 0
        total = len(dataset)
        start_time = time.time()

        for p in dataset:
            predicted = knn.classify(p.x, p.y, k)
            if predicted == p.label:
                correct += 1

        elapsed = time.time() - start_time
        accuracy = (correct / total) * 100
        accuracies[k] = accuracy

        print(f"Spravne klasifikovane: {correct} / {total}")
        print(f"Uspesnost: {accuracy:.2f} %")
        print(f"Cas behu:  {elapsed:.2f} s")

        print(f"Vykreslujem 2D plochu pre k = {k}...")
        surfaces[k] = Visualizer.compute_surface_grid(knn, k, resolution=250)

    Visualizer.plot_all_surfaces(surfaces, accuracies)


if __name__ == "__main__":
    main()