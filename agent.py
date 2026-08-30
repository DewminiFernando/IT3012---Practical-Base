# agent.py
import random
from collections import deque
import heapq
import math
from logic_engine import KnowledgeBase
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
        if percept.get("food_here", False):
            return "Suck"

        if percept.get("wall_ahead", False):
            return "Left"

        return "Up"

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

            if self.last_action == "TurnLeft":
                action = "TurnRight"
            elif self.last_action == "TurnRight":
                action = "TurnLeft"
            elif (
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
            One of 'BFS', 'DFS', 'UCS', or 'AStar'.  Defaults to 'BFS'.
        """
        active_algo = active_algo.upper()
        if active_algo not in ('BFS', 'DFS', 'UCS', 'ASTAR'):
            raise ValueError(f"Unknown algorithm '{active_algo}'. Choose 'BFS', 'DFS', 'UCS', or 'AStar'.")
        self.active_algo = active_algo
        self.plan: list = []   # queue of action strings to execute

        self.kb = KnowledgeBase()

        self.kb.tell_rule(
            ["TargetVisible", "HasDust"],
            "SafeToEngage"
        )

        self.kb.tell_rule(
            ["SafeToEngage", "BloodseekerMissing"],
            "Retreat"
        )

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

            # Run the chosen search algorithm
            if self.active_algo == 'BFS':
                self.plan = self.bfs_search(agent_pos, goal, walls, grid_size)
            elif self.active_algo == 'DFS':
                self.plan = self.dfs_search(agent_pos, goal, walls, grid_size)
            elif self.active_algo == 'UCS':
                self.plan = self.ucs_search(agent_pos, goal, walls, grid_size)
            elif self.active_algo == 'ASTAR':
                tile_facts = percept.get("tile_facts", {})
                self.plan = self.astar_search(
                    agent_pos, goal, walls, grid_size, heuristic_type='manhattan', tile_facts=tile_facts
                )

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

    # ------------------------------------------------------------------
    # Heuristic distance helpers  (Step 1.1)
    # ------------------------------------------------------------------

    def manhattan_distance(self, pos, goal):
        """Return the Manhattan (city-block) distance between pos and goal."""
        return abs(pos[0] - goal[0]) + abs(pos[1] - goal[1])

    def euclidean_distance(self, pos, goal):
        """Return the straight-line (Euclidean) distance between pos and goal."""
        return math.sqrt((pos[0] - goal[0]) ** 2 + (pos[1] - goal[1]) ** 2)

    # ------------------------------------------------------------------
    # A* Search – Priority Queue ordered by f(n) = g(n) + h(n)
    # ------------------------------------------------------------------

    def astar_search(
        self,
        start_pos,
        goal_pos,
        walls,
        grid_size,
        heuristic_type='manhattan',
        tile_facts=None
    ):
        """A* Search (graph search with a reached set).

        Uses a min-heap ordered by f(n) = g(n) + h(n), where g(n) is the
        cumulative step cost and h(n) is the chosen admissible heuristic.
        Guaranteed to find the optimal path when the heuristic is admissible.

        Parameters
        ----------
        start_pos      : (x, y) starting position
        goal_pos       : (x, y) single target position
        walls          : iterable of (x, y) wall positions
        grid_size      : (width, height) of the grid
        heuristic_type : 'manhattan' (default) or 'euclidean'

        Returns a list of action strings, or [] if no path exists.
        """
        if tile_facts is None:
            tile_facts = {}

        start_pos = tuple(start_pos)
        goal_pos  = tuple(goal_pos)

        # Select heuristic function
        if heuristic_type == 'euclidean':
            heuristic = self.euclidean_distance
        else:
            heuristic = self.manhattan_distance

        # Initialise the priority queue and reached set
        frontier       = []
        reached_states = set()

        g_cost = 0
        h_cost = heuristic(start_pos, goal_pos)
        f_cost = g_cost + h_cost
        heapq.heappush(frontier, (f_cost, g_cost, start_pos, []))

        while frontier:
            f_cost, g_cost, current_pos, path_taken = heapq.heappop(frontier)

            # Skip if already expanded
            if current_pos in reached_states:
                continue

            # Goal check
            if current_pos == goal_pos:
                return path_taken

            # Mark as expanded
            reached_states.add(current_pos)

            # Expand neighbours
            for action, neighbor in self._successors(current_pos, walls, grid_size):
                if neighbor in reached_states:
                    continue

                self.kb.clear_facts()

                neighbour_facts = tile_facts.get(neighbor, set())

                for fact in neighbour_facts:
                    self.kb.tell_fact(fact)

                self.kb.forward_chain()

                if "Retreat" in self.kb.facts:
                    continue

                new_g_cost = g_cost + 1
                new_h_cost = heuristic(neighbor, goal_pos)
                new_f_cost = new_g_cost + new_h_cost
                new_path   = path_taken + [action]
                heapq.heappush(
                    frontier,
                    (new_f_cost, new_g_cost, neighbor, new_path)
                )

        return []   # no path found


if __name__ == "__main__":
    agent = SearchAgent()
    start = (0, 0)
    goal  = (3, 4)
    print(f"Manhattan Distance: {agent.manhattan_distance(start, goal)}")
    print(f"Euclidean Distance: {agent.euclidean_distance(start, goal)}")