# k-NN classifier on a 2D plane with spatial grid indexing

An incremental k-nearest-neighbours classifier for 40 000 points in 4 classes. Every classified point is added to the space and affects later decisions. Nearest-neighbour search uses a spatial grid instead of brute force.

Built in Python as an assignment for the *Artificial Intelligence* course at FIIT STU Bratislava.

## How it works

- **Data:** 20 initial labelled points (5 per class) in the square [-5000, 5000]². The generator then creates 10 000 points per class, alternating R, G, B, P. Each point falls in its class's quadrant with 99 % probability and anywhere on the plane with 1 % probability. Coordinates never repeat.
- **Spatial grid:** the plane is split into 20×20 cells of 500×500. The search expands in rings of cells around the query point and stops once the next ring cannot hold anything closer than the current k-th neighbour. This avoids scanning all points.
- **Max-heap of size k** keeps the k closest neighbours found so far.
- **Voting:** majority class wins. A tie goes to the class whose nearest point is closer.
- **Visualisation:** each of the 250×250 pixels is coloured by the classifier's prediction, for k = 1, 3, 7 and 15.

## Results

| k | Accuracy |
|---|---:|
| 1 | 75.00 % |
| 3 | 75.08 % |
| 7 | 69.42 % |
| 15 | 66.81 % |

![Decision surfaces for k = 1, 3, 7, 15](vysledky_2d_plochy.png)

## Running

```
pip install numpy matplotlib
python main.py
```

## Structure

```
main.py              runs the 4 experiments and prints accuracy and time
DatasetGenerator.py  initial points and random dataset generation
KNNClassifier.py     grid index, k-nearest search, voting
Visualizer.py        decision-surface plots
```
