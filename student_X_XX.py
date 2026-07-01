try:
    from snake_platform import BaseSnakeAI, Direction
except ImportError:
    # 本地没有比赛平台时用于简单测试；正式比赛会使用老师提供的 snake_platform。
    from enum import Enum

    class Direction(Enum):
        UP = 0
        DOWN = 1
        LEFT = 2
        RIGHT = 3

    class BaseSnakeAI:
        def __init__(self):
            self.name = "My Snake"


from collections import deque
import heapq


class MySnake(BaseSnakeAI):
    """竞赛增强版贪吃蛇 AI：A* 寻路 + 空间评估 + 对手预测 + 单步极小化搜索。"""

    DIRECTIONS = (Direction.UP, Direction.DOWN, Direction.LEFT, Direction.RIGHT)
    DELTA = {
        Direction.UP: (0, -1),
        Direction.DOWN: (0, 1),
        Direction.LEFT: (-1, 0),
        Direction.RIGHT: (1, 0),
    }
    OPPOSITE = {
        Direction.UP: Direction.DOWN,
        Direction.DOWN: Direction.UP,
        Direction.LEFT: Direction.RIGHT,
        Direction.RIGHT: Direction.LEFT,
    }

    def __init__(self):
        super().__init__()
        self.name = "Hybrid Search Snake"

    def next_move(self, game_state):
        """平台每回合调用一次，返回 Direction 枚举值。"""
        legal_moves = self._legal_moves_for_me(game_state)
        if not legal_moves:
            return getattr(game_state, "my_direction", Direction.RIGHT)

        best_move = legal_moves[0]
        best_score = None

        for move in legal_moves:
            score = self._evaluate_first_move(game_state, move)
            if best_score is None or score > best_score:
                best_score = score
                best_move = move

        return best_move

    def _evaluate_first_move(self, game_state, move):
        """对一个候选方向打分，分数越高越值得走。"""
        my_next = self._move(self._to_cell(game_state.my_head), move)
        enemy_moves = self._legal_moves_for_enemy(game_state)
        if not enemy_moves:
            enemy_moves = [getattr(game_state, "enemy_direction", Direction.LEFT)]

        static_score = self._static_move_score(game_state, move)

        # 对抗思想：假设敌方会选择对我最不利的可行动作，取最坏情况。
        worst_reply_score = None
        for enemy_move in enemy_moves:
            enemy_next = self._move(self._to_cell(game_state.enemy_head), enemy_move)
            reply_score = self._score_after_simultaneous_move(
                game_state, move, enemy_move, my_next, enemy_next
            )
            if worst_reply_score is None or reply_score < worst_reply_score:
                worst_reply_score = reply_score

        return static_score + 0.7 * worst_reply_score

    def _static_move_score(self, game_state, move):
        head = self._to_cell(game_state.my_head)
        food = self._to_cell(game_state.food)
        enemy_head = self._to_cell(game_state.enemy_head)
        nxt = self._move(head, move)

        blocked_after = self._blocked_cells_after_my_move(game_state, move)
        area = self._flood_fill_area(nxt, blocked_after, game_state.width, game_state.height)
        my_len = len(game_state.my_body)
        enemy_len = len(game_state.enemy_body)
        board_size = game_state.width * game_state.height
        current_blocked = (
            set(self._body_cells(game_state.my_body)[:-1])
            | set(self._body_cells(game_state.enemy_body))
        )
        current_food_dist = self._shortest_distance(
            head,
            food,
            current_blocked,
            game_state.width,
            game_state.height,
        )

        my_path = self._astar(
            nxt,
            food,
            blocked_after,
            game_state.width,
            game_state.height,
        )
        enemy_blocked = self._enemy_path_blocked_cells(game_state)
        enemy_path = self._astar(
            enemy_head,
            food,
            enemy_blocked,
            game_state.width,
            game_state.height,
        )
        my_food_dist = len(my_path) - 1 if my_path else None
        enemy_food_dist = len(enemy_path) - 1 if enemy_path else None

        territory_blocked = set(blocked_after)
        territory_blocked.discard(nxt)
        territory_blocked.discard(enemy_head)
        my_territory, enemy_territory, neutral = self._voronoi_territory(
            nxt,
            enemy_head,
            territory_blocked,
            game_state.width,
            game_state.height,
        )
        tail_reachable = self._can_reach_tail_after_move(game_state, move)
        enemy_next_cells = self._enemy_possible_next_cells(game_state)
        open_neighbors = self._open_neighbor_count(
            nxt, blocked_after, game_state.width, game_state.height
        )

        score = 0
        score += area * 22
        score += my_territory * 10
        score -= enemy_territory * 6
        score += neutral * 2
        score += open_neighbors * 12

        # 吃食物不是唯一目标：只有在空间足够、安全性可控时才强烈奖励。
        if my_food_dist is not None:
            score += max(0, 150 - my_food_dist * 10)
            if current_food_dist is not None:
                score += (current_food_dist - my_food_dist) * 180
            if enemy_food_dist is None or my_food_dist < enemy_food_dist:
                score += 55
            elif my_food_dist == enemy_food_dist and my_len >= enemy_len:
                score += 20
            else:
                score -= 45
        else:
            score -= 35

        if nxt == food:
            if area >= min(board_size // 2, my_len + 5):
                score += 120
            else:
                score -= 180

        if tail_reachable:
            score += 45
        else:
            score -= 90

        # 危险格：敌方下一步也可能到达，属于头对头高风险。
        if nxt in enemy_next_cells:
            score -= 160

        # 较长时可以压缩对方空间；较短时避免贴近敌方蛇头。
        distance_to_enemy = self._manhattan(nxt, enemy_head)
        if my_len > enemy_len:
            score += max(0, 7 - distance_to_enemy) * 6
        else:
            score += min(distance_to_enemy, 8) * 6

        if move == getattr(game_state, "my_direction", None):
            score += 4

        return score

    def _score_after_simultaneous_move(
        self, game_state, my_move, enemy_move, my_next, enemy_next
    ):
        my_body = self._body_cells(game_state.my_body)
        enemy_body = self._body_cells(game_state.enemy_body)
        food = self._to_cell(game_state.food)
        width, height = game_state.width, game_state.height

        if not self._inside(my_next, width, height):
            return -100000

        if my_next == enemy_next:
            collision_score = -100000
        else:
            collision_score = 0

        my_grows = my_next == food
        enemy_grows = enemy_next == food
        new_my_body = [my_next] + (my_body if my_grows else my_body[:-1])
        new_enemy_body = [enemy_next] + (enemy_body if enemy_grows else enemy_body[:-1])

        my_blockers = set(new_my_body[1:]) | set(new_enemy_body)
        if my_next in my_blockers:
            return -100000

        area = self._flood_fill_area(my_next, my_blockers, width, height)
        territory_blocked = set(my_blockers)
        territory_blocked.discard(my_next)
        territory_blocked.discard(enemy_next)
        my_territory, enemy_territory, neutral = self._voronoi_territory(
            my_next, enemy_next, territory_blocked, width, height
        )
        food_dist = self._shortest_distance(my_next, food, my_blockers, width, height)

        score = collision_score
        score += area * 22
        score += my_territory * 12
        score -= enemy_territory * 7
        score += neutral
        if food_dist is None:
            score -= 25
        else:
            score += max(0, 70 - food_dist * 6)

        return score

    def _legal_moves_for_me(self, game_state):
        return self._legal_moves(
            head=self._to_cell(game_state.my_head),
            body=self._body_cells(game_state.my_body),
            other_body=self._body_cells(game_state.enemy_body),
            direction=getattr(game_state, "my_direction", None),
            food=self._to_cell(game_state.food),
            width=game_state.width,
            height=game_state.height,
        )

    def _legal_moves_for_enemy(self, game_state):
        return self._legal_moves(
            head=self._to_cell(game_state.enemy_head),
            body=self._body_cells(game_state.enemy_body),
            other_body=self._body_cells(game_state.my_body),
            direction=getattr(game_state, "enemy_direction", None),
            food=self._to_cell(game_state.food),
            width=game_state.width,
            height=game_state.height,
        )

    def _legal_moves(self, head, body, other_body, direction, food, width, height):
        moves = []
        body_set = set(body)
        other_set = set(other_body)

        for move in self.DIRECTIONS:
            if len(body) > 1 and direction is not None and move == self.OPPOSITE.get(direction):
                continue

            nxt = self._move(head, move)
            if not self._inside(nxt, width, height):
                continue

            # 不吃食物时，自己的尾巴会移动，所以尾巴当前格可作为通道。
            if nxt == food:
                own_blocked = body_set
            else:
                own_blocked = set(body[:-1])

            # 对方尾巴是否移动不确定，保守视为障碍。
            if nxt in own_blocked or nxt in other_set:
                continue

            moves.append(move)

        return moves

    def _blocked_cells_after_my_move(self, game_state, move):
        head = self._to_cell(game_state.my_head)
        food = self._to_cell(game_state.food)
        my_body = self._body_cells(game_state.my_body)
        enemy_body = self._body_cells(game_state.enemy_body)
        nxt = self._move(head, move)

        if nxt == food:
            new_my_body = [nxt] + my_body
        else:
            new_my_body = [nxt] + my_body[:-1]

        return set(new_my_body[1:]) | set(enemy_body)

    def _enemy_path_blocked_cells(self, game_state):
        my_body = self._body_cells(game_state.my_body)
        enemy_body = self._body_cells(game_state.enemy_body)
        return set(enemy_body[:-1]) | set(my_body)

    def _enemy_possible_next_cells(self, game_state):
        enemy_head = self._to_cell(game_state.enemy_head)
        enemy_body = self._body_cells(game_state.enemy_body)
        blocked = set(enemy_body[:-1]) | set(self._body_cells(game_state.my_body))
        cells = set()

        for move in self.DIRECTIONS:
            if (
                len(enemy_body) > 1
                and move == self.OPPOSITE.get(getattr(game_state, "enemy_direction", None))
            ):
                continue
            nxt = self._move(enemy_head, move)
            if self._inside(nxt, game_state.width, game_state.height) and nxt not in blocked:
                cells.add(nxt)

        return cells

    def _can_reach_tail_after_move(self, game_state, move):
        head = self._to_cell(game_state.my_head)
        food = self._to_cell(game_state.food)
        my_body = self._body_cells(game_state.my_body)
        enemy_body = self._body_cells(game_state.enemy_body)
        nxt = self._move(head, move)

        if not my_body:
            return True

        if nxt == food:
            new_my_body = [nxt] + my_body
            blocked = set(new_my_body[1:]) | set(enemy_body)
        else:
            new_my_body = [nxt] + my_body[:-1]
            blocked = set(new_my_body[1:-1]) | set(enemy_body)

        tail = new_my_body[-1]
        path = self._astar(nxt, tail, blocked, game_state.width, game_state.height)
        return bool(path)

    def _astar(self, start, goal, blocked, width, height):
        if start == goal:
            return [start]

        heap = []
        counter = 0
        heapq.heappush(heap, (self._manhattan(start, goal), 0, counter, start))
        parent = {start: None}
        best_g = {start: 0}

        while heap:
            _, cost, _, cur = heapq.heappop(heap)
            if cur == goal:
                return self._build_path(parent, start, goal)
            if cost != best_g.get(cur):
                continue

            for move in self.DIRECTIONS:
                nxt = self._move(cur, move)
                if not self._inside(nxt, width, height):
                    continue
                if nxt in blocked and nxt != goal:
                    continue

                new_cost = cost + 1
                if new_cost >= best_g.get(nxt, 10**9):
                    continue

                best_g[nxt] = new_cost
                parent[nxt] = cur
                counter += 1
                priority = new_cost + self._manhattan(nxt, goal)
                heapq.heappush(heap, (priority, new_cost, counter, nxt))

        return []

    def _shortest_distance(self, start, goal, blocked, width, height):
        path = self._astar(start, goal, blocked, width, height)
        if not path:
            return None
        return len(path) - 1

    def _build_path(self, parent, start, goal):
        path = []
        cur = goal
        while cur is not None:
            path.append(cur)
            cur = parent.get(cur)
        path.reverse()
        if path and path[0] == start:
            return path
        return []

    def _flood_fill_area(self, start, blocked, width, height):
        if not self._inside(start, width, height) or start in blocked:
            return 0

        queue = deque([start])
        visited = {start}

        while queue:
            cur = queue.popleft()
            for move in self.DIRECTIONS:
                nxt = self._move(cur, move)
                if not self._inside(nxt, width, height):
                    continue
                if nxt in blocked or nxt in visited:
                    continue
                visited.add(nxt)
                queue.append(nxt)

        return len(visited)

    def _voronoi_territory(self, my_head, enemy_head, blocked, width, height):
        my_dist = self._distance_map(my_head, blocked, width, height)
        enemy_dist = self._distance_map(enemy_head, blocked, width, height)

        my_cells = 0
        enemy_cells = 0
        neutral_cells = 0

        for y in range(height):
            for x in range(width):
                cell = (x, y)
                if cell in blocked:
                    continue

                md = my_dist.get(cell)
                ed = enemy_dist.get(cell)
                if md is None and ed is None:
                    continue
                if ed is None or (md is not None and md < ed):
                    my_cells += 1
                elif md is None or ed < md:
                    enemy_cells += 1
                else:
                    neutral_cells += 1

        return my_cells, enemy_cells, neutral_cells

    def _distance_map(self, start, blocked, width, height):
        if not self._inside(start, width, height) or start in blocked:
            return {}

        queue = deque([start])
        dist = {start: 0}

        while queue:
            cur = queue.popleft()
            for move in self.DIRECTIONS:
                nxt = self._move(cur, move)
                if not self._inside(nxt, width, height):
                    continue
                if nxt in blocked or nxt in dist:
                    continue
                dist[nxt] = dist[cur] + 1
                queue.append(nxt)

        return dist

    def _open_neighbor_count(self, cell, blocked, width, height):
        count = 0
        for move in self.DIRECTIONS:
            nxt = self._move(cell, move)
            if self._inside(nxt, width, height) and nxt not in blocked:
                count += 1
        return count

    def _direction_between(self, a, b):
        ax, ay = a
        bx, by = b
        dx, dy = bx - ax, by - ay
        for direction, delta in self.DELTA.items():
            if delta == (dx, dy):
                return direction
        return Direction.RIGHT

    def _move(self, cell, direction):
        dx, dy = self.DELTA[direction]
        return cell[0] + dx, cell[1] + dy

    def _inside(self, cell, width, height):
        x, y = cell
        return 0 <= x < width and 0 <= y < height

    def _to_cell(self, position):
        return position.x, position.y

    def _body_cells(self, body):
        return [self._to_cell(pos) for pos in body]

    def _manhattan(self, a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])
