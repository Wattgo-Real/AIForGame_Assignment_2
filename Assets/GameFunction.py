import pygame
import math
import heapq
import copy
import numpy as np

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from Assets.AgentScript import Agent_2D
    from Assets.MapScript import MapObstacle

def to_pygame_degree(degree):
    degree = degree + 270
    return degree

def to_screen(pos, screen_height, scale = 1):
    return pygame.Vector2(pos.x * scale, screen_height - pos.y * scale)

def draw_arrow(screen, start, end, color = (255, 0, 0), body_width = 2, head_width = 10):
    # Draw line segment
    pygame.draw.line(screen, color, start, end, body_width)
    
    # Calculate angle
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    angle = math.atan2(dy, dx)

    # Calculate the three points at the head of the arrow.
    p1 = (end[0] - head_width * math.cos(angle - math.pi / 6),
          end[1] - head_width * math.sin(angle - math.pi / 6))
    p2 = (end[0] - head_width * math.cos(angle + math.pi / 6),
          end[1] - head_width * math.sin(angle + math.pi / 6))
    
    # Draw the head of the arrow
    pygame.draw.polygon(screen, color, [end, p1, p2])

def load_2d_obj(file):
    vertices = []
    edges = []

    with open(file, 'r') as f:
        for line in f:
            parts = line.split()
            if not parts: continue
            
            if parts[0] == 'v':
                x, y = float(parts[1]), float(parts[2])
                vertices.append(pygame.Vector2(x, y))
            
            elif parts[0] == 'f':
                idx = [int(p.split('/')[0]) - 1 for p in parts[1:]][::-1]
                for i in range(len(idx)):
                    edges.append([idx[i], idx[(i + 1) % len(idx)]])

    return vertices, edges

def FindTheDistanceBetweenPointAndPath(p1, p2, point):
    """
        Find The point on the line segment closest to the given point.
    """
    p1_to_p2 = p2 - p1
    agent_to_p1 = point - p1
    
    # Projection scale t (from p1 to p2)
    t = agent_to_p1.dot(p1_to_p2) / p1_to_p2.length_squared()

    # t = 0, This means the projection point is exactly at p1
    # t = 1, This means the projection point is exactly at p2
    t = max(0, min(1, t))
    
    # The point on the line segment closest to the given point.
    closest_point = p1 + t * p1_to_p2
    return closest_point
    
def AddNodeToUndirectedGraph(add_node : pygame.Vector2, node_list : list[pygame.Vector2], path_list, CollisionDetectionByRay, min_path = -1, max_path = -1):
    """
        Add a node to the Undirected Graph and return the new node_list and path_list.

        Parameter :
            min_path -> Limit the minimum path length
            max_path -> Limit the minimum path length
    """
    
    p1 = add_node
    for i, p2 in enumerate(node_list):
        isC, hitInfo = CollisionDetectionByRay(p1, p2)
        if isC == False:
            length = (p1-p2).length()
            if length > 800:
                continue

            # Filter out paths that are too short or too long
            if min_path != -1 and length < min_path:
                continue
            if max_path != -1 and length > max_path:
                continue

            j = len(node_list)
            # Add paths in path_list
            key, value = i, [j, length]
            if path_list.get(key, -1) == -1:
                path_list[key] = [value]
            else:
                path_list[key].append(value)

            key, value = j, [i, length]
            if path_list.get(key, -1) == -1:
                path_list[key] = [value]
            else:
                path_list[key].append(value)

    node_list.append(add_node)
    return node_list, path_list

def PathFindingByAStar(start_point : pygame.Vector2, end_point : pygame.Vector2, 
                        MapObstacle : "MapObstacle", AttendantAgent : list["Agent_2D"] = None, 
                        heuristic_type : int = 0, isDijkstras = False):
    if MapObstacle.MapType == 0:
        return PathFindingByAStar_Waypoint(start_point, end_point, MapObstacle, heuristic_type, isDijkstras)
    elif MapObstacle.MapType == 1:
        return PathFindingByAStar_NavMesh(start_point, end_point, MapObstacle, AttendantAgent, heuristic_type, isDijkstras)

def PathFindingByAStar_Waypoint(start_point : pygame.Vector2, end_point : pygame.Vector2, 
                        MapObstacle : "MapObstacle", 
                        heuristic_type : int = 0, isDijkstras = False):
    """
        Use A Star algorithm to finding shortest path in the undirected graph.

        return path, loop_times : 
            path -> position list in the path
            loop_times -> number of loops in the A Star algorithm
    """
    node_pos_list = MapObstacle.node_pos_list
    path_idx_dict = MapObstacle.path_idx_dict

    s_idx = len(node_pos_list)
    e_idx = len(node_pos_list) + 1
    
    # Avoid deepcopy: use shallow copy for node_list 
    # and shallow copy for path_dict and its adjacency lists.
    node_list = list(node_pos_list)
    path_dict = {k: list(v) for k, v in path_idx_dict.items()}

    node_list, path_dict = AddNodeToUndirectedGraph(start_point.copy(), node_list, path_dict, MapObstacle.CollisionDetectionByRay)
    node_list, path_dict = AddNodeToUndirectedGraph(end_point, node_list, path_dict, MapObstacle.CollisionDetectionByRay)

    # Fast heuristic calculation using NumPy for existing nodes
    target_np = np.array([end_point.x, end_point.y])
    diff = MapObstacle.node_pos_arr - target_np
    dist_s = start_point - end_point
    if heuristic_type == 0:
        heuristic_list = np.linalg.norm(diff, axis=1).tolist() + [dist_s.length()]
    elif heuristic_type == 1:
        heuristic_list = np.sum(np.abs(diff), axis=1).tolist() + [abs(dist_s.x) + abs(dist_s.y)]
    elif heuristic_type == 2 or heuristic_type == 3:
        abs_diff = np.abs(diff)
        heuristic_list = (np.max(abs_diff, axis=1) + 0.414 * np.min(abs_diff, axis=1)).tolist() + \
                        [max(abs(dist_s.x), abs(dist_s.y)) + 0.414 * min(abs(dist_s.x), abs(dist_s.y))]
    heuristic_list.append(0.0)

    # Priority Queue: (f_score, current_idx)
    open_set = []
    heapq.heappush(open_set, (heuristic_list[s_idx], s_idx))
    
    # Record the shortest distance from the starting point to this node.
    g_score = [float('inf')] * len(node_list)
    g_score[s_idx] = 0
    
    # Use for backtracking.
    came_from = {}
    
    loop_times = 0
    while open_set:
        loop_times += 1
        # Get the node with the smallest f_score.
        current_f, current = heapq.heappop(open_set)

        # If you reach the target node, begin backtracking.
        if current == e_idx:
            path = [node_list[current]]

            # Backtracking to find the path.
            while current in came_from:
                current = came_from[current]
                path.append(node_list[current])
            path.reverse()
            return path, loop_times

        # Check all neighbors of the current node
        if current not in path_dict:
            continue
        
        for neighbor_idx, weight in path_dict[current]:
            # Calculate the new_g_score.
            new_g_score = g_score[current] + weight
            
            # If this path is the shortest
            if new_g_score < g_score[neighbor_idx]:
                came_from[neighbor_idx] = current
                g_score[neighbor_idx] = new_g_score
                if isDijkstras == False:
                    f_score = new_g_score + heuristic_list[neighbor_idx]
                else:
                    f_score = new_g_score
                    
                heapq.heappush(open_set, (f_score, neighbor_idx))
    return [], 0

def PathFindingByAStar_NavMesh(start_point : pygame.Vector2, end_point : pygame.Vector2, 
                        MapObstacle : "MapObstacle", AttendantAgent : list["Agent_2D"] = None,
                        heuristic_type : int = 0, isDijkstras = False):
    """
        Use A Star algorithm to finding shortest path in the undirected graph.

        return path, loop_times : 
            path -> position list in the path
            loop_times -> number of loops in the A Star algorithm
    """
    node_list = MapObstacle.node_pos_list
    path_dict = MapObstacle.path_idx_dict

    s_idx, _ = FindNearestNavMeshIdx(start_point, MapObstacle.nav_mesh)
    e_idx, _ = FindNearestNavMeshIdx(end_point, MapObstacle.nav_mesh)

    # Fast heuristic calculation using NumPy
    heuristic_list = []
    if MapObstacle.node_pos_arr.size > 0:
        target_np = np.array([end_point.x, end_point.y])
        diff = MapObstacle.node_pos_arr - target_np
        if heuristic_type == 0:
            heuristic_list = np.linalg.norm(diff, axis=1)
        elif heuristic_type == 1:
            heuristic_list = np.sum(np.abs(diff), axis=1)
        elif heuristic_type == 2:
            abs_diff = np.abs(diff)
            heuristic_list = np.max(abs_diff, axis=1) + 0.414 * np.min(abs_diff, axis=1)
        elif heuristic_type == 3:
            abs_diff = np.abs(diff)
            heuristic_list = np.max(abs_diff, axis=1) + 0.414 * np.min(abs_diff, axis=1)
            # Add penalty for heuristic type 3
            if AttendantAgent is not None:
                for agent in AttendantAgent:
                    get_idx, in_nav_mesh = FindNearestNavMeshIdx(agent.pos2D, MapObstacle.nav_mesh)
                    if in_nav_mesh:
                        heuristic_list[get_idx] += 800

    # Priority Queue: (f_score, current_idx)
    open_set = []
    heapq.heappush(open_set, (heuristic_list[s_idx], s_idx))
    
    # Record the shortest distance from the starting point to this node.
    g_score = [float('inf')] * len(node_list)
    g_score[s_idx] = 0
    
    # Use for backtracking.
    came_from = {}
    
    loop_times = 0
    while open_set:
        loop_times += 1
        # Get the node with the smallest f_score.
        current_f, current = heapq.heappop(open_set)

        # If you reach the target node, begin backtracking.
        if current == e_idx:
            path_idx = [current]
            
            # Backtracking to find the path.
            while current in came_from:
                current = came_from[current]
                path_idx.append(current)

            path_idx.reverse()
            path = FunnelAlgorithm(start_point, end_point, path_idx, MapObstacle)
            path = SmoothPath(path)
            return path, loop_times

        # Check all neighbors of the current node
        if current not in path_dict:
            continue
        
        for neighbor_idx, weight in path_dict[current]:
            # Calculate the new_g_score.
            new_g_score = g_score[current] + weight
            
            # If this path is the shortest
            if new_g_score < g_score[neighbor_idx]:
                came_from[neighbor_idx] = current
                g_score[neighbor_idx] = new_g_score
                if isDijkstras == False:
                    f_score = new_g_score + heuristic_list[neighbor_idx]
                else:
                    f_score = new_g_score
                
                heapq.heappush(open_set, (f_score, neighbor_idx))
    return [], 0

def FunnelAlgorithm(start_point : pygame.Vector2, end_point : pygame.Vector2,
                    path_idx : list[int], ObstacleController : "MapObstacle") -> list[pygame.Vector2]:
    """
        Use Funnel algorithm to find the shortest path in the nav mesh.
        Standard String Pulling implementation.
    """
    if len(path_idx) <= 1:
        return [start_point, end_point]
        
    nav_mesh = ObstacleController.nav_mesh
    path_idx_contant = ObstacleController.path_idx_contant

    # portals: list of (left, right) points
    portals = []
    portal_edge = []

    portals.append((start_point, start_point))

    for i in range(len(path_idx) - 1):
        r1, r2 = path_idx[i], path_idx[i+1]
        edge = path_idx_contant[r1][r2]
        rv, lv = FunnelAlgorithm_GetRightLeftVertex(nav_mesh[r1], nav_mesh[r2], edge)
        portals.append((lv, rv)) # Store as (left, right)
        portal_edge.append(edge)
        
    
    portals.append((end_point, end_point))

    # String Pulling
    def triarea2(a, b, c):
        ax, ay = b.x - a.x, b.y - a.y
        bx, by = c.x - a.x, c.y - a.y
        return bx * ay - ax * by

    path = [start_point.copy()]
    apex = start_point
    portal_left = start_point
    portal_right = start_point
    
    left_idx = 0
    right_idx = 0

    fit_dir = False

    i = 1
    while i < len(portals):
        left, right = portals[i]
        skip_right_check = False
        if i >= 2 and i < len(portals) - 1:
            if abs(portal_edge[i-2] - portal_edge[i-1]) == 2:
                if fit_dir == 0:
                    path.append(left)
                    apex = left
                    portal_left = apex
                    portal_right = apex
                    left_idx = right_idx = left_idx + 1
                    i = left_idx + 1
                    continue
                elif fit_dir == 1:
                    path.append(right)
                    apex = right
                    portal_left = apex
                    portal_right = apex
                    left_idx = right_idx = right_idx + 1
                    i = right_idx + 1
                    continue



        # Update right vertex
        if triarea2(apex, portal_right, right) <= 0:
            if apex == portal_left or triarea2(apex, portal_left, right) > 0:
                # Tighten the funnel
                portal_right = right
                right_idx = i
            else:
                # Right overstepped left, insert left and restart
                fit_dir = 0
                if portal_left != path[-1]:
                    path.append(portal_left)
                apex = portal_left
                portal_left = apex
                portal_right = apex
                left_idx = right_idx = left_idx
                i = left_idx + 1
                continue
                
        # Update left vertex
        if triarea2(apex, portal_left, left) >= 0:
            if apex == portal_right or triarea2(apex, portal_right, left) < 0:
                # Tighten the funnel
                portal_left = left
                left_idx = i
            else:
                # Left overstepped right, insert right and restart
                fit_dir = 1
                if portal_right != path[-1]:
                    path.append(portal_right)
                apex = portal_right
                portal_left = apex
                portal_right = apex
                left_idx = right_idx = right_idx
                i = right_idx + 1
                continue

        fit_dir = 2
        i += 1
        
    if path[-1] != end_point:
        path.append(end_point)
    
    return path

def FunnelAlgorithm_GetRightLeftVertex(rect1 : pygame.Rect, rect2 : pygame.Rect, contact_edge):
    """
    Get the right and left vertex of the two rectangles.
    contact_edge = 0 -> rect2 is on the bottom of rect1
    contact_edge = 1 -> rect2 is on the left of rect1
    contact_edge = 2 -> rect2 is on the top of rect1
    contact_edge = 3 -> rect2 is on the right of rect1

    return right_vertex, left_vertex :
        right_vertex -> right vertex of the two rectangles
        left_vertex -> left vertex of the two rectangles
    """
    if contact_edge == 0:
        if rect1.right < rect2.right:
            right_vertex = pygame.Vector2(rect1.right, rect1.bottom)
        else:
            right_vertex = pygame.Vector2(rect2.right, rect1.bottom)
        if rect1.left > rect2.left:
            left_vertex = pygame.Vector2(rect1.left, rect1.bottom)
        else:
            left_vertex = pygame.Vector2(rect2.left, rect1.bottom)
    elif contact_edge == 1:
        if rect1.bottom < rect2.bottom:
            right_vertex = pygame.Vector2(rect1.left, rect1.bottom)
        else:
            right_vertex = pygame.Vector2(rect1.left, rect2.bottom)
        if rect1.top > rect2.top:
            left_vertex = pygame.Vector2(rect1.left, rect1.top)
        else:
            left_vertex = pygame.Vector2(rect1.left, rect2.top)
    elif contact_edge == 2:
        if rect1.left > rect2.left:
            right_vertex = pygame.Vector2(rect1.left, rect1.top)
        else:
            right_vertex = pygame.Vector2(rect2.left, rect1.top)
        if rect1.right < rect2.right:
            left_vertex = pygame.Vector2(rect1.right, rect1.top)
        else:
            left_vertex = pygame.Vector2(rect2.right, rect1.top)
    elif contact_edge == 3:
        if rect1.top > rect2.top:
            right_vertex = pygame.Vector2(rect1.right, rect1.top)
        else:
            right_vertex = pygame.Vector2(rect1.right, rect2.top)
        if rect1.bottom < rect2.bottom:
            left_vertex = pygame.Vector2(rect1.right, rect1.bottom)
        else:
            left_vertex = pygame.Vector2(rect1.right, rect2.bottom)
    return right_vertex, left_vertex

def FindNearestNavMeshIdx(point : pygame.Vector2, nav_mesh : list[pygame.Rect]) -> int:
    """
    Find the nearest index of the nav mesh to the point.

    return idx, is_in_nav_mesh :
        idx -> index of the nav mesh
        is_in_nav_mesh -> boolean
    """
    min_dist = float('inf')
    best_idx = -1

    for i, rect in enumerate(nav_mesh):
        # 1. if the point is in the rectangle, return the index.
        if rect.collidepoint(point.x, point.y):
            return i, True

        # 2. if the point is not in the rectangle, calculate the distance between the point and the rectangle.
        # find the nearest coordinate on the rectangle to the point (dx, dy)
        nearest_x = max(rect.left, min(point.x, rect.right))
        nearest_y = max(rect.top, min(point.y, rect.bottom))
        
        # calculate the distance between the point and the nearest coordinate.
        dist_sq = (point.x - nearest_x)**2 + (point.y - nearest_y)**2
        
        if dist_sq < min_dist:
            min_dist = dist_sq
            best_idx = i
            
    return best_idx, False

def SmoothPath(path : list[pygame.Vector2], ) -> list[pygame.Vector2]:
    make_path = [path[0]]
    add_dist = 25
    
    normal = pygame.Vector2(path[1].y - path[0].y, path[0].x - path[1].x).normalize()
    for i in range(1, len(path) - 1):
        new_normal = pygame.Vector2(path[i+1].y - path[i].y, path[i].x - path[i+1].x).normalize()
        c = new_normal.cross(normal)
        if c < -0.1:
            make_path.append(path[i] + normal * add_dist)
            make_path.append(path[i] + new_normal * add_dist)
        elif c > 0.1:
            make_path.append(path[i] - normal * add_dist)
            make_path.append(path[i] - new_normal * add_dist)

        normal = new_normal

    make_path.append(path[-1])
    return make_path

def find_point_on_path(agent_pos, path, look_ahead_dist=50):
    if len(path) == 1:
        return path[0]

    closest_p = path[0]
    best_dist_sq = float('inf')
    current_segment_idx = 0

    # 1. find the nearest point on the path to the agent (projection point)
    for i in range(len(path) - 1):
        p1 = path[i]
        p2 = path[i+1]
        
        # line vector and agent vector
        line_vec = p2 - p1
        line_len_sq = line_vec.length_squared()
        
        if line_len_sq < 0.0001:
            projection = p1
        else:
            t = (agent_pos - p1).dot(line_vec) / line_len_sq
            t = max(0, min(1, t))
            projection = p1 + t * line_vec
            
        dist_sq = (agent_pos - projection).length_squared()
        if dist_sq <= best_dist_sq + 1:
            best_dist_sq = dist_sq
            closest_p = projection
            current_segment_idx = i

    # 2. from the projection point, move forward along the path by look_ahead_dist
    remaining_dist = look_ahead_dist
    search_p = closest_p
    
    for i in range(current_segment_idx, len(path) - 1):
        p1 = search_p # first is projection point, then is node
        p2 = path[i+1]
        
        seg_vec = p2 - p1
        seg_len = seg_vec.length()
        
        if seg_len >= remaining_dist:
            # the target is on this line segment
            if seg_len > 0.0001:
                target_point = p1 + seg_vec.normalize() * remaining_dist
            else:
                target_point = p1
            return target_point
        else:
            # this segment is not long enough, subtract the length and continue to the next segment
            remaining_dist -= seg_len
            search_p = p2

    return path[-1]

def is_point_in_polygon(point: pygame.Vector2, vertices: list[pygame.Vector2]) -> bool:
    """
    Ray casting algorithm to determine if a point is inside a polygon.
    """
    inside = False
    n = len(vertices)
    if n < 3:
        return False
        
    p1x, p1y = vertices[0].x, vertices[0].y
    for i in range(n + 1):
        p2x, p2y = vertices[i % n].x, vertices[i % n].y
        if point.y > min(p1y, p2y):
            if point.y <= max(p1y, p2y):
                if point.x <= max(p1x, p2x):
                    if p1y != p2y:
                        xinters = (point.y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                    if p1x == p2x or point.x <= xinters:
                        inside = not inside
        p1x, p1y = p2x, p2y
    return inside

def line_intersection(p1: pygame.Vector2, p2: pygame.Vector2, p3: pygame.Vector2, p4: pygame.Vector2) -> bool:
    """
    Check if two line segments (p1-p2) and (p3-p4) intersect.
    """
    def cross_product(a, b, c):
        return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)

    d1 = cross_product(p3, p4, p1)
    d2 = cross_product(p3, p4, p2)
    d3 = cross_product(p1, p2, p3)
    d4 = cross_product(p1, p2, p4)

    if (((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and
        ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0))):
        return True

    # Standard "on segment" check for collinear cases
    def on_segment(p, a, b):
        return min(a.x, b.x) <= p.x <= max(a.x, b.x) and min(a.y, b.y) <= p.y <= max(a.y, b.y)

    if d1 == 0 and on_segment(p1, p3, p4): 
        return True
    if d2 == 0 and on_segment(p2, p3, p4): 
        return True
    if d3 == 0 and on_segment(p3, p1, p2): 
        return True
    if d4 == 0 and on_segment(p4, p1, p2): 
        return True

    return False
