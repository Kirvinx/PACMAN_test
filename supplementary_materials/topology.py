"""Maze analysis: junctions, dead ends, articulation points and trap regions
(pockets) with their depth."""

from collections import deque


class MapTopologyAnalyzer:

    def __init__(self, walls):
        # Analyse the maze: junctions, dead ends, articulation points and traps.
        self.walls = walls
        self.width, self.height = walls.width, walls.height

        self.legal_positions = []
        self.legal_positions_set = set()
        self.neighbors = {}
        self.degree = {}

        self.junction_nodes = set()
        self.corridor_nodes = set()
        self.dead_end_nodes = set()

        self.compressed_adj = {}
        self.articulation_nodes = set()

        self.pocket_id = {}
        self.pockets = []
        self.pocket_exits = []
        self.main_pocket = None
        self.off_pockets = []
        self.pocket_risk_dist = {}

        self._build_grid_graph()
        self._build_compressed_graph()
        self._compute_articulation_points()
        self._compute_pocket_regions()
        self._compute_pocket_risks()


    def is_articulation_tile(self, pos):
        # True if the cell is an articulation point.
        return pos in self.articulation_nodes

    def is_junction(self, pos):
        # True if the cell is a junction.
        return pos in self.junction_nodes

    def is_in_trap_region(self, pos):
        # True if the cell is inside a dead-end region.
        pocket = self.pocket_id.get(pos)
        return pocket is not None and pocket in self.off_pockets

    def trap_depth(self, pos):
        # Steps from the cell to the exit of its dead-end region.
        return self.pocket_risk_dist.get(pos, 0)


    def _build_grid_graph(self):
        # Build the cell graph and find junctions and dead ends.
        for x in range(self.width):
            for y in range(self.height):
                if self.walls[x][y]:
                    continue
                pos = (x, y)
                self.legal_positions.append(pos)
                self.legal_positions_set.add(pos)

        for x, y in self.legal_positions:
            nbs = []
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = x + dx, y + dy
                if (
                    0 <= nx < self.width
                    and 0 <= ny < self.height
                    and not self.walls[nx][ny]
                ):
                    nbs.append((nx, ny))
            self.neighbors[(x, y)] = nbs
            self.degree[(x, y)] = len(nbs)

        for pos, deg in self.degree.items():
            if deg == 1:
                self.dead_end_nodes.add(pos)
            elif deg == 2:
                self.corridor_nodes.add(pos)
            elif deg >= 3:
                self.junction_nodes.add(pos)

    def _build_compressed_graph(self):
        # Collapse corridors into edges between junctions and dead ends.
        entry_tiles = set()
        for j in self.junction_nodes:
            for nb in self.neighbors[j]:
                if nb not in self.junction_nodes and nb not in self.dead_end_nodes:
                    entry_tiles.add(nb)

        self.compressed_nodes = (
            self.junction_nodes | self.dead_end_nodes | entry_tiles
        )
        self.compressed_adj = {node: [] for node in self.compressed_nodes}

        for node in self.compressed_nodes:
            for nb in self.neighbors[node]:
                if nb in self.compressed_nodes:
                    self.compressed_adj[node].append((nb, 1))
                else:
                    prev, curr, length = node, nb, 1
                    while curr not in self.compressed_nodes:
                        nbs = [p for p in self.neighbors[curr] if p != prev]
                        if not nbs:
                            break
                        prev, curr = curr, nbs[0]
                        length += 1
                    if curr in self.compressed_nodes:
                        self.compressed_adj[node].append((curr, length))

        for node, edges in self.compressed_adj.items():
            uniq = {}
            for nb, dist in edges:
                if nb not in uniq or dist < uniq[nb]:
                    uniq[nb] = dist
            self.compressed_adj[node] = [(nb, d) for nb, d in uniq.items()]

    def _compute_articulation_points(self):
        # Find articulation points with Tarjan's algorithm.
        index, lowlink = {}, {}
        current = [0]
        self.articulation_nodes = set()

        def dfs(u, parent=None):
            # Depth-first search that tracks low-link values.
            index[u] = lowlink[u] = current[0]
            current[0] += 1
            child_count, is_art = 0, False

            for v, _ in self.compressed_adj.get(u, []):
                if v == parent:
                    continue
                if v not in index:
                    child_count += 1
                    dfs(v, u)
                    lowlink[u] = min(lowlink[u], lowlink[v])
                    if parent is not None and lowlink[v] >= index[u]:
                        is_art = True
                else:
                    lowlink[u] = min(lowlink[u], index[v])

            if parent is None and child_count > 1:
                is_art = True
            if is_art:
                self.articulation_nodes.add(u)

        for node in self.compressed_nodes:
            if node not in index:
                dfs(node)

        self.articulation_nodes = {
            n for n in self.articulation_nodes if n not in self.junction_nodes
        }

        self._prune_nested_articulations_on_compressed()

    def _prune_nested_articulations_on_compressed(self):
        # Keep only articulation points on the main component.
        if not self.articulation_nodes:
            return

        comp_id = {}
        components = []

        for node in self.compressed_nodes:
            if node in self.articulation_nodes or node in comp_id:
                continue

            cid = len(components)
            stack = [node]
            comp_id[node] = cid
            comp_nodes = {node}

            while stack:
                u = stack.pop()
                for v, _ in self.compressed_adj.get(u, []):
                    if v in self.articulation_nodes or v in comp_id:
                        continue
                    comp_id[v] = cid
                    comp_nodes.add(v)
                    stack.append(v)

            components.append(comp_nodes)

        if not components:
            return

        main_comp = self._find_main_component_id(components)

        filtered = set()
        for a in self.articulation_nodes:
            for v, _ in self.compressed_adj.get(a, []):
                if v in self.articulation_nodes:
                    continue
                cid = comp_id.get(v)
                if cid == main_comp:
                    filtered.add(a)
                    break

        self.articulation_nodes = filtered


    def _find_main_component_id(self, components):
        # Pick the main component (symmetric and on both halves).
        mid_x = (self.width - 1) / 2.0

        def spans_both_sides(nodes):
            # True if the cells reach both halves of the map.
            left  = any(x < mid_x for x, y in nodes)
            right = any(x > mid_x for x, y in nodes)
            return left and right

        def rotate180(nodes):
            # Cells rotated by 180 degrees.
            return {
                (self.width - 1 - x, self.height - 1 - y)
                for (x, y) in nodes
            }

        candidates = []
        symmetric_only = []

        for i, nodes in enumerate(components):
            if isinstance(nodes, list):
                nodes_set = set(nodes)
            else:
                nodes_set = nodes
                
            rotated = rotate180(nodes_set)
            symmetric = (rotated == nodes_set)

            if symmetric:
                symmetric_only.append(i)
                if spans_both_sides(nodes_set):
                    candidates.append(i)

        if candidates:
            return candidates[0]
        if symmetric_only:
            return symmetric_only[0]

        return max(range(len(components)), key=lambda i: len(components[i]))

    def _compute_pocket_regions(self):
        # Group cells cut off by articulation points into pockets.
        visited = set()
        self.pocket_id, self.pockets, self.pocket_exits = {}, [], []

        for pos in self.legal_positions:
            if pos in visited or pos in self.articulation_nodes:
                continue

            stack = [pos]
            visited.add(pos)
            comp, exits = [], set()

            while stack:
                u = stack.pop()
                comp.append(u)
                for v in self.neighbors[u]:
                    if v in self.articulation_nodes:
                        exits.add(v)
                    elif v not in visited:
                        visited.add(v)
                        stack.append(v)

            idx = len(self.pockets)
            self.pockets.append(comp)
            self.pocket_exits.append(exits)
            for p in comp:
                self.pocket_id[p] = idx

        if self.pockets:
            self.main_pocket = self._find_main_component_id(self.pockets)
            self.off_pockets = [i for i in range(len(self.pockets)) if i != self.main_pocket]
        else:
            self.main_pocket = None
            self.off_pockets = []

    def _compute_pocket_risks(self):
        # Depth of each cell inside its pocket.
        self.pocket_risk_dist = {}

        for art in self.articulation_nodes:
            self.pocket_risk_dist[art] = 1

        for pos in self.dead_end_nodes:
            nbs = self.neighbors.get(pos, [])
            if nbs and nbs[0] in self.junction_nodes:
                self.pocket_risk_dist[pos] = 1

        for i in self.off_pockets:
            exits = self.pocket_exits[i]
            if not exits:
                continue

            q, visited = deque(), set()
            for exit_tile in exits:
                for nb in self.neighbors.get(exit_tile, []):
                    if self.pocket_id.get(nb) == i and nb not in visited:
                        visited.add(nb)
                        self.pocket_risk_dist[nb] = 2
                        q.append(nb)

            while q:
                u = q.popleft()
                du = self.pocket_risk_dist[u]
                for v in self.neighbors[u]:
                    if v in visited or self.pocket_id.get(v) != i:
                        continue
                    visited.add(v)
                    self.pocket_risk_dist[v] = du + 1
                    q.append(v)

    def _attach_doors_to_off_pockets(self):
        # Add the door cell to each pocket it opens.
        if not self.off_pockets:
            return

        for i in self.off_pockets:
            for door in self.pocket_exits[i]:
                if door in self.pocket_id:
                    continue

                if any(self.pocket_id.get(nb) == i for nb in self.neighbors.get(door, [])):
                    self.pocket_id[door] = i
                    self.pockets[i].append(door)
