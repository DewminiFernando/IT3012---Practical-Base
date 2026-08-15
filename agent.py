# agent.py
import random
from collections import deque
import heapq
class GreedyGridAgent:
    """A simple agent that tries to move around systematically to clear the grid."""

    def __init__(self):
        self.actions_pool = ['Up', 'Down', 'Left', 'Right']

    def sense_and_act(self, percept: dict) -> str:
        # If standing directly on food, or just wander / move towards coordinates
        pos = percept['agent_pos']
        # Simple heuristic or fallback random sweep
        return random.choice(self.actions_pool)

class SimpleReflexAgent:
    def sense_and_act(self, percept):
        # Rule 1: IF food is in the current cell, THEN suck
        if percept.get("food_here", False):
            return "Suck"

        # Rule 2: IF there is a wall ahead, THEN turn left
        if percept.get("wall_ahead", False):
            return "TurnLeft"

        # Rule 3: ELSE move forward
        return "MoveForward"

class ModelBasedAgent:
    def __init__(self):
        # Internal memory
        self.visited_cells = {(0, 0)}
        self.blocked_cells = set()

        # Agent's estimated internal state
        self.position = (0, 0)
        self.facing = "Up"

        # Previous information
        self.last_action = None
        self.last_percept = None

    def sense_and_act(self, percept):
        directions = ["Up", "Right", "Down", "Left"]

        offsets = {
            "Up": (0, 1),
            "Right": (1, 0),
            "Down": (0, -1),
            "Left": (-1, 0)
        }

        # ---------------------------------
        # 1. Update internal state
        # ---------------------------------

        # Update facing direction using the previous action
        if self.last_action == "TurnLeft":
            current_index = directions.index(self.facing)
            self.facing = directions[(current_index - 1) % 4]

        elif self.last_action == "TurnRight":
            current_index = directions.index(self.facing)
            self.facing = directions[(current_index + 1) % 4]

        # Update estimated position after a successful forward movement
        elif (
            self.last_action == "MoveForward"
            and self.last_percept is not None
            and not self.last_percept["wall_ahead"]
        ):
            dx, dy = offsets[self.facing]

            self.position = (
                self.position[0] + dx,
                self.position[1] + dy
            )

        # Remember the current cell
        self.visited_cells.add(self.position)

        # Sensor model: remember the wall detected ahead
        if percept["wall_ahead"]:
            dx, dy = offsets[self.facing]

            blocked_position = (
                self.position[0] + dx,
                self.position[1] + dy
            )

            self.blocked_cells.add(blocked_position)

        # ---------------------------------
        # 2. Condition-action rules
        # ---------------------------------

        if percept["food_here"]:
            action = "Suck"

        elif percept["wall_ahead"]:
            current_index = directions.index(self.facing)

            left_direction = directions[(current_index - 1) % 4]
            right_direction = directions[(current_index + 1) % 4]

            left_dx, left_dy = offsets[left_direction]
            right_dx, right_dy = offsets[right_direction]

            left_position = (
                self.position[0] + left_dx,
                self.position[1] + left_dy
            )

            right_position = (
                self.position[0] + right_dx,
                self.position[1] + right_dy
            )

            # IF wall ahead AND left side was visited/blocked,
            # THEN turn right
            if (
                left_position in self.visited_cells
                or left_position in self.blocked_cells
            ):
                action = "TurnRight"
            else:
                action = "TurnLeft"

        else:
            dx, dy = offsets[self.facing]

            forward_position = (
                self.position[0] + dx,
                self.position[1] + dy
            )

            # Avoid repeatedly visiting the same forward cell
            if forward_position in self.visited_cells:
                action = "TurnRight"
            else:
                action = "MoveForward"

        # Store current information for the next step
        self.last_action = action
        self.last_percept = percept.copy()

        return action


class SearchAgent:
    """An agent that plans a full path to the nearest food using uninformed search.

    The percept must contain:
        'agent_pos'  : (x, y) tuple of the agent's current position
        'grid_size'  : (width, height) of the grid
        'walls'      : list of (x, y) wall positions
        'all_food'   : list of (x, y) food positions

    The agent pre-computes a path with the chosen algorithm and then executes
    it one step at a time via sense_and_act().
    """

    # Cardinal moves and their (dx, dy) offsets
    MOVES = {
        'Up':    (0,  1),
        'Down':  (0, -1),
        'Left':  (-1, 0),
        'Right': (1,  0),
    }

    def __init__(self, active_algo: str = 'BFS'):
        """
        Parameters
        ----------
        active_algo : str
            One of 'BFS', 'DFS', or 'UCS'.  Defaults to 'BFS'.
        """
        active_algo = active_algo.upper()
        if active_algo not in ('BFS', 'DFS', 'UCS'):
            raise ValueError(f"Unknown algorithm '{active_algo}'. Choose 'BFS', 'DFS', or 'UCS'.")
        self.active_algo = active_algo
        self.plan: list = []   # queue of action strings to execute

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def sense_and_act(self, percept: dict) -> str:
        """Return the next action toward the nearest food.

        If the current plan is exhausted (or there is no plan yet), a new
        search is triggered using the selected algorithm.  The closest food
        pellet (by Manhattan distance) is chosen as the single goal.
        """
        agent_pos = tuple(percept['agent_pos'])
        all_food  = [tuple(f) for f in percept['all_food']]

        # Re-plan whenever the action queue runs out
        if not self.plan:
            walls     = set(tuple(w) for w in percept['walls'])
            grid_size = percept['grid_size']

            if not all_food:
                return 'Up'   # No food left – idle

            # Select the closest food pellet by Manhattan distance as the goal
            goal = min(
                all_food,
                key=lambda f: abs(f[0] - agent_pos[0]) + abs(f[1] - agent_pos[1])
            )

            # Run the chosen uninformed search algorithm
            if self.active_algo == 'BFS':
                self.plan = self.bfs_search(agent_pos, goal, walls, grid_size)
            elif self.active_algo == 'DFS':
                self.plan = self.dfs_search(agent_pos, goal, walls, grid_size)
            else:
                self.plan = self.ucs_search(agent_pos, goal, walls, grid_size)

            if not self.plan:
                return 'Up'   # No reachable food found – idle

        return self.plan.pop(0)

    # ------------------------------------------------------------------
    # Helper: successor states
    # ------------------------------------------------------------------

    @staticmethod
    def _successors(pos, walls, grid_size):
        """Yield (action, next_pos) for every valid move from *pos*."""
        width, height = grid_size
        x, y = pos
        for action, (dx, dy) in SearchAgent.MOVES.items():
            nx, ny = x + dx, y + dy
            if 0 <= nx < width and 0 <= ny < height and (nx, ny) not in walls:
                yield action, (nx, ny)

    # ------------------------------------------------------------------
    # BFS – FIFO queue, explores shallowest nodes first
    # ------------------------------------------------------------------

    def bfs_search(self, start, goal, walls, grid_size) -> list:
        """Breadth-First Search (graph search with a reached set).

        Uses a deque as a FIFO queue so that nodes are expanded in
        level-order (shallowest first).  Guaranteed to find the
        shortest path (fewest steps) on an unweighted grid.

        Parameters
        ----------
        start     : (x, y) starting position
        goal      : (x, y) single target position
        walls     : iterable of (x, y) wall positions
        grid_size : (width, height) of the grid

        Returns a list of action strings, or [] if no path exists.
        """
        start = tuple(start)
        goal  = tuple(goal)

        if start == goal:
            return []

        # frontier: each entry is (position, path_so_far)
        frontier = deque()
        frontier.append((start, []))

        # reached set – prevents revisiting already-explored states
        reached = {start}

        while frontier:
            pos, path = frontier.popleft()   # FIFO: pop from the LEFT

            for action, next_pos in self._successors(pos, walls, grid_size):
                if next_pos == goal:
                    return path + [action]   # goal found

                if next_pos not in reached:
                    reached.add(next_pos)
                    frontier.append((next_pos, path + [action]))

        return []   # no path found

    # ------------------------------------------------------------------
    # DFS – LIFO stack, explores deepest nodes first
    # ------------------------------------------------------------------

    def dfs_search(self, start, goal, walls, grid_size) -> list:
        """Depth-First Search (graph search with a reached set).

        Uses a plain Python list as a LIFO stack so that the most
        recently added node is always expanded next.  DFS does NOT
        guarantee the shortest path but uses less memory than BFS.

        Parameters
        ----------
        start     : (x, y) starting position
        goal      : (x, y) single target position
        walls     : iterable of (x, y) wall positions
        grid_size : (width, height) of the grid

        Returns a list of action strings, or [] if no path exists.
        """
        start = tuple(start)
        goal  = tuple(goal)

        if start == goal:
            return []

        # frontier: each entry is (position, path_so_far)
        frontier = []
        frontier.append((start, []))

        # reached set – prevents infinite loops on cyclic grids
        reached = {start}

        while frontier:
            pos, path = frontier.pop()       # LIFO: pop from the RIGHT

            for action, next_pos in self._successors(pos, walls, grid_size):
                if next_pos == goal:
                    return path + [action]   # goal found

                if next_pos not in reached:
                    reached.add(next_pos)
                    frontier.append((next_pos, path + [action]))

        return []   # no path found

    # ------------------------------------------------------------------
    # UCS – Priority Queue ordered by cumulative path cost g(n)
    # ------------------------------------------------------------------

    def ucs_search(self, start, goal, walls, grid_size) -> list:
        """Uniform-Cost Search (graph search with a reached set).

        Uses a min-heap (heapq) ordered by the total path cost g(n).
        Each step has a uniform cost of 1, so on this grid UCS is
        equivalent to BFS, but the structure generalises to weighted
        graphs.  Guaranteed to find the optimal (lowest-cost) path.

        Parameters
        ----------
        start     : (x, y) starting position
        goal      : (x, y) single target position
        walls     : iterable of (x, y) wall positions
        grid_size : (width, height) of the grid

        Returns a list of action strings, or [] if no path exists.
        """
        start = tuple(start)
        goal  = tuple(goal)

        if start == goal:
            return []

        # frontier: each entry is (cost, tie_breaker, position, path)
        # tie_breaker is a counter that keeps the heap stable when costs
        # are equal (tuples are compared element-by-element by heapq).
        counter = 0
        frontier = []
        heapq.heappush(frontier, (0, counter, start, []))

        # reached set – only expand a state the first time we reach it
        # (first time = minimum cost, because the heap is ordered by cost)
        reached = {start}

        while frontier:
            cost, _, pos, path = heapq.heappop(frontier)  # min-cost first

            for action, next_pos in self._successors(pos, walls, grid_size):
                new_cost = cost + 1   # uniform step cost = 1

                if next_pos == goal:
                    return path + [action]   # goal found at optimal cost

                if next_pos not in reached:
                    reached.add(next_pos)
                    counter += 1
                    heapq.heappush(frontier, (new_cost, counter, next_pos, path + [action]))

        return []   # no path found