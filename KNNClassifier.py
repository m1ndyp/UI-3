import heapq

class KNNClassifier:
    MIN_COORD = -5000
    MAX_COORD = 5000
    CELL_SIZE = 500

    def __init__(self, initial_points: list):
        self.grid_dim = (self.MAX_COORD - self.MIN_COORD) // self.CELL_SIZE
        self.grid = [
            [[] for _ in range(self.grid_dim)] for _ in range(self.grid_dim)
        ]

        for point in initial_points:
            self._add_point(point.x, point.y, point.label)

    def _get_cell(self, coord:int) -> int:
        idx = (coord - self.MIN_COORD) // self.CELL_SIZE
        if idx < 0:
            return 0
        if idx >= self.grid_dim:
            return self.grid_dim - 1
        return idx

    def _add_point(self, x: int, y: int, label: str):
        cx = self._get_cell(x)
        cy = self._get_cell(y)
        self.grid[cx][cy].append((x, y, label))

    def _find_k_nearest(self, qx: int, qy: int, k: int) -> list:
        qcx = self._get_cell(qx)
        qcy = self._get_cell(qy)

        heap = []
        max_r = max(qcx, self.grid_dim - 1 - qcx, qcy, self.grid_dim - 1 - qcy)
        for r in range(max_r + 1):
            if len(heap) == k and r > 0:
                min_dist = (r - 1) * self.CELL_SIZE
                if min_dist * min_dist >= -heap[0][0]:
                    break
            if r == 0:
                cells = [(qcx, qcy)]
            else:
                cells = []
                for cx in range(qcx - r, qcx + r + 1):
                    if 0 <= cx < self.grid_dim:
                        if 0 <= qcy - r < self.grid_dim:
                            cells.append((cx, qcy - r))
                        if 0 <= qcy + r < self.grid_dim:
                            cells.append((cx, qcy + r))
                for cy in range(qcy - r + 1, qcy + r):
                    if 0 <= cy < self.grid_dim:
                        if 0 <= qcx - r < self.grid_dim:
                            cells.append((qcx - r, cy))
                        if 0 <= qcx + r < self.grid_dim:
                            cells.append((qcx + r, cy))

            for cx, cy in cells:
                for px, py, label in self.grid[cx][cy]:
                    d2 = (px - qx) ** 2 + (py - qy) **2
                    if len(heap) < k:
                        heapq.heappush(heap, (-d2, label))
                    elif d2 < -heap[0][0]:
                        heapq.heapreplace(heap, (-d2, label))

        return [(-neg_d2, label) for neg_d2, label in sorted(heap, reverse=True)]

    def _vote(self, neighbors: list) -> str:
        counts = {}
        nearest_d2 = {}

        for d2, label in neighbors:
            counts[label] = counts.get(label, 0) + 1
            if label not in nearest_d2:
                nearest_d2[label] = d2

        return max(counts.keys(), key=lambda lbl: (counts[lbl], -nearest_d2[lbl]))

    def classify(self, x: int, y: int, k: int) -> str:
        neighbors = self._find_k_nearest(x, y, k)
        predicted = self._vote(neighbors)
        self._add_point(x, y, predicted)
        return predicted

    def predict_only(self, x: int, y: int, k: int) -> str:
        neighbors = self._find_k_nearest(x, y, k)
        return self._vote(neighbors)
