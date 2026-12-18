import random

class Point:
    def __init__(self, x: int, y: int, label: str):
        self.x = int(x)
        self.y = int(y)
        self.label = label

class DatasetGenerator:
    COLOR_MAP = {
        'R': 'red',
        'G': 'green',
        'B': 'blue',
        'P': 'purple'
    }

    INITIAL_POINTS = {
        'R': [(-4500, -4400), (-4100, -3000), (-1800, -2400), (-2500, -3400), (-2000, -1400)],
        'G': [(4500, -4400), (4100, -3000), (1800, -2400), (2500, -3400), (2000, -1400)],
        'B': [(-4500, 4400), (-4100, 3000), (-1800, 2400), (-2500, 3400), (-2000, 1400)],
        'P': [(4500, 4400), (4100, 3000), (1800, 2400), (2500, 3400), (2000, 1400)]
    }

    def __init__(self):
        self.used_coordinates = set()

    def get_initial_points(self):
        points = []
        for label, coords in self.INITIAL_POINTS.items():
            for x, y in coords:
                self.used_coordinates.add((x, y))
                points.append(Point(x, y, label))
        return points

    def generate_coordinate_for_class(self, label: str):
        if random.random() >= 0.99:
            return random.randint(-5000, 5000), random.randint(-5000, 5000)

        if label == "R":
            x = random.randint(-5000, 499)
            y = random.randint(-5000, 499)
        elif label == "G":
            x = random.randint(-499, 5000)
            y = random.randint(-5000, 499)
        elif label == "B":
            x = random.randint(-5000, 499)
            y = random.randint(-499, 5000)
        elif label == "P":
            x = random.randint(-499, 5000)
            y = random.randint(-499, 5000)
        else: 
            raise ValueError(f"Neznama trieda: {label}")
        
        return x, y

    def generate_dataset(self, points_per_class: int = 10000):
        labels = ['R', 'G', 'B', 'P']
        dataset = []

        for i in range(points_per_class):
            for label in labels:
                while True:
                    x, y = self.generate_coordinate_for_class(label)
                    if (x, y) not in self.used_coordinates:
                        self.used_coordinates.add((x, y))
                        dataset.append(Point(x, y, label))
                        break
        self.used_coordinates.clear()
        return dataset