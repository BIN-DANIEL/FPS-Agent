import heapq
import math
import numpy as np

DISTANCE_SCALE = 160.0

class GoalFeatures:
    def __init__(self, row, goal):
        nodes = row['nav']['nodes']
        self.positions = np.asarray([n['position'] for n in nodes], dtype=np.float64)
        indices = {n['id']: i for i, n in enumerate(nodes)}
        reverse = [[] for _ in nodes]
        for edge in row['nav']['edges']:
            if edge['kind'] == 'ladder':
                continue
            a, b = indices[edge['from']], indices[edge['to']]
            cost = math.dist(self.positions[a], self.positions[b])
            reverse[b].append((a, cost))
            if edge['kind'] == 'walk':
                reverse[a].append((b, cost))
        self.goal = np.asarray(goal, dtype=np.float64)
        end = int(np.argmin(np.sum((self.positions-self.goal)**2, axis=1)))
        costs = np.full(len(nodes), np.inf)
        costs[end] = math.dist(self.positions[end], self.goal)
        queue = [(float(costs[end]), end)]
        while queue:
            value, node = heapq.heappop(queue)
            if value != costs[node]:
                continue
            for other, cost in reverse[node]:
                new = value + cost
                if new < costs[other]:
                    costs[other] = new
                    heapq.heappush(queue, (new, other))
        reachable = np.isfinite(costs)
        self.positions, self.costs = self.positions[reachable], costs[reachable]

    def __call__(self, position, yaw):
        delta = self.positions-np.asarray(position)
        squared = np.sum(delta*delta, axis=1)
        nearest = int(np.argmin(squared))
        remaining = math.sqrt(float(squared[nearest])) + float(self.costs[nearest])
        direction = math.atan2(-(self.goal[1]-position[1]), self.goal[0]-position[0])
        relative = direction-yaw
        return [math.sin(relative), math.cos(relative), remaining/DISTANCE_SCALE]
