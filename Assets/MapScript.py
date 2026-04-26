
import pygame
from collections import deque
import numpy as np
import math
import os
import time

import Assets.GameFunction as GF

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from Assets.AgentScript import Agent_2D

class HitInfo():
    def __init__(self, ray_start : pygame.Vector2, ray_end : pygame.Vector2, hitPoint : pygame.Vector2, hitNormal : pygame.Vector2, hitDistance : float):
        """
        ray_start : pygame.Vector2
            starting position of the ray
        ray_end : pygame.Vector2
            ending position of the ray
        hitPoint : pygame.Vector2
            hit position
        hitNotmal : pygame.Vector2
            Normal direction of the colliding object
        hitDistance : float
            Distance between collider and target
        """
        self.ray_start = ray_start
        self.ray_end = ray_end

        self.hitPoint = hitPoint
        self.hitNormal = hitNormal
        self.hitDistance = hitDistance

        # How long it travels before hitting the obstacle. 
        # Negitive value means that it won't hit the obstacle.
        self.t = -1

class ObstaclesByShape():
    def __init__(self, shape_info, 
                    location : pygame.Vector2 = pygame.Vector2(0,0), 
                    rotation_deg : float = 0, 
                    scale : pygame.Vector2 = pygame.Vector2(1,1)):
        """
        shape_info:  points list of a face (nd.array or list, shape = [N, 2])
        """

        self.scale = scale
        self.rotation_deg = rotation_deg
        self.location = location

        # [N, 2], points list of a face
        if isinstance(shape_info, str):
            self.vertices, self.edges = GF.load_2d_obj(shape_info)
            self.num_of_vertices = len(self.vertices)
        else:
            self.num_of_vertices = len(shape_info)
            self.vertices = [pygame.Vector2(shape_info[i][0], shape_info[i][1]) for i in range(self.num_of_vertices)]
            self.edges = [[i, (i+1) % self.num_of_vertices] for i in range(self.num_of_vertices)]
        
        
        self.ApplyScale()
        self.ApplyRotation()
        self.ApplyLocation()

        self.color = (200,200,200)

        # normal vector of the line
        self.normals = self.GetNormal()

    def GetNormal(self):
        normals = []
        for line_index in self.edges:
            edge = self.vertices[line_index[0]] - self.vertices[line_index[1]]
            if edge.length() > 0:
                n = pygame.Vector2(-edge.y, edge.x).normalize()
            else:
                n = pygame.Vector2(0, 0) 
            normals.append(n)
        return normals
    
    def ApplyScale(self):
        for i in range(self.num_of_vertices):
            self.vertices[i] = self.vertices[i].elementwise() * self.scale

    def ApplyRotation(self):
        for i in range(self.num_of_vertices):
            self.vertices[i] = self.vertices[i].rotate(self.rotation_deg)

    def ApplyLocation(self):
        for i in range(self.num_of_vertices):
            self.vertices[i] = self.vertices[i] + self.location
    
    def GetConvexNode(self, limit_deg = 0):
        """
            limit_angle -> If the angle between the two normal directions less than this angle, it will be excluded.
        """
        get_nodes = []
        for i in range(len(self.edges)):
            N1 = self.normals[i-1]
            N2 = self.normals[i]
            if N1.cross(N2) > math.sin(limit_deg * math.pi/ 180):
                node = self.vertices[self.edges[i][0]].copy()
                add_to_node = pygame.Vector2(0,0)
                add_to_node += N1
                add_to_node += N2
                node += add_to_node.normalize() * 30
                get_nodes.append(node)

        return get_nodes

class MapObstacle():
    def __init__(self, Map = 0, MapType = 1):
        self.shape_square = [[1,1],[-1,1],[-1,-1],[1,-1]]
        self.shape_triangle = [[0,1],[-0.866,-0.5],[0.866,-0.5]]
   
        self.Obstacle_list = []
        self.MapType = MapType

        # for (A* algorithm)
        self.node_pos_list = []
        self.path_idx_dict = {}

        # Navigation Mesh (List of pygame.Rect representing free space)
        self.nav_mesh = []
        
        self.shape_1 = [[1,1],[-1,1],[-1,-1],[0,-1],[0,0],[1,0]]
        self.shape_c = "./2D Object/C_shape.obj"
        self.map_file = "./2D Object/Map.obj"
        
        self.grid_size = 100
        self.padding = 50
        self.occupancy_grid = None
        self.occupancy_obsId = None

        t0 = time.perf_counter()
        self.map_file = f"./2D Object/Map{Map+1}.obj"
        self.Obstacle_list = self.Obstacle_list + self.LoadMapFile(self.map_file)

        self.GenerateNavMesh()
        self.MakeUndirectedGraph()

        self.global_screen_scale = 1
        print("Map loaded in %.4f seconds" % (time.perf_counter() - t0))
        print("Number of nodes: %d" % (np.sum([1 for i in self.path_idx_dict.keys() if len(self.path_idx_dict[i]) != 0])))
        print("Number of edges: %d" % (np.sum([len(self.path_idx_dict[i]) for i in self.path_idx_dict.keys()])))

    def LoadMapFile(self, file):
        obstacle_list = []

        # If can't find the file, return empty list.
        if not os.path.exists(file):
            return obstacle_list

        vertices = []
        faces = []
        with open(file, 'r') as f:
            for line in f:
                parts = line.split()
                if not parts: continue
                
                if parts[0] == 'v':
                    x, y = float(parts[1]), float(parts[2])
                    # Scan for grid bounds: apply 100x scale used in ObstaclesByShape
                    vertices.append(pygame.Vector2(x * 100, y * 100))
                
                if parts[0] == 'f':
                    faces.append(parts[1:])

        # Initialize Grid if not already initialized
        if self.occupancy_grid is None:
            min_x = min(v.x for v in vertices) - self.padding
            max_x = max(v.x for v in vertices) + self.padding
            min_y = min(v.y for v in vertices) - self.padding
            max_y = max(v.y for v in vertices) + self.padding

            # Snap bounds to grid
            self.min_x = math.floor(min_x / self.grid_size) * self.grid_size
            self.min_y = math.floor(min_y / self.grid_size) * self.grid_size
            max_x = math.ceil(max_x / self.grid_size) * self.grid_size
            max_y = math.ceil(max_y / self.grid_size) * self.grid_size

            self.cols = int((max_x - self.min_x) / self.grid_size)
            self.rows = int((max_y - self.min_y) / self.grid_size)
            self.occupancy_grid = np.zeros((self.rows, self.cols), dtype=bool)
            self.occupancy_obsId = np.empty((self.rows, self.cols), dtype=object)
            for r in range(self.rows):
                for c in range(self.cols):
                    self.occupancy_obsId[r, c] = []

        # Process faces
        for face_parts in faces:
            idx = [int(p.split('/')[0]) - 1 for p in face_parts][::-1]
            # Get raw vertices for ObstaclesByShape (it scales them by 100 again internally)
            v_raw = [vertices[i] for i in idx]
            obs = ObstaclesByShape(v_raw, 
                                    pygame.Vector2(0, 0), 
                                    rotation_deg = 0)
            obs_id = len(obstacle_list)
            obstacle_list.append(obs)
            self.MarkObstacleInGrid(obs, obs_id)

        return obstacle_list

    def MarkObstacleInGrid(self, obs, obs_id):
        """
        Determines which cells are occupied by the obstacle and marks them in the occupancy_grid.
        Also records the obstacle ID in occupancy_obsId.
        Only checks cells within the obstacle's bounding box.
        """
        if self.occupancy_grid is None or self.occupancy_obsId is None:
            return

        # Calculate local bounding box in grid coordinates
        obs_min_x = min(v.x for v in obs.vertices)
        obs_max_x = max(v.x for v in obs.vertices)
        obs_min_y = min(v.y for v in obs.vertices)
        obs_max_y = max(v.y for v in obs.vertices)

        grid_min_c = max(0, int((obs_min_x - self.min_x) / self.grid_size))
        grid_max_c = min(self.cols - 1, int((obs_max_x - self.min_x) / self.grid_size))
        grid_min_r = max(0, int((obs_min_y - self.min_y) / self.grid_size))
        grid_max_r = min(self.rows - 1, int((obs_max_y - self.min_y) / self.grid_size))

        for r in range(grid_min_r, grid_max_r + 1):
            for c in range(grid_min_c, grid_max_c + 1):
                # We still need to check if the cell is occupied by THIS obstacle
                # to add its ID to occupancy_obsId, even if occupancy_grid is already True.
                
                rect_x = self.min_x + c * self.grid_size
                rect_y = self.min_y + r * self.grid_size
                
                # Use conservative check as requested (+1, -2)
                cell_rect = pygame.Rect(rect_x + 1, rect_y + 1, self.grid_size - 2, self.grid_size - 2)
                
                # Inlined IsCellOccupied logic for this specific obstacle
                occupied = False
                corners = [
                    pygame.Vector2(cell_rect.left, cell_rect.top),
                    pygame.Vector2(cell_rect.right, cell_rect.top),
                    pygame.Vector2(cell_rect.right, cell_rect.bottom),
                    pygame.Vector2(cell_rect.left, cell_rect.bottom)
                ]
                
                # 1. Check if any corner of the cell is inside the polygon
                for p in corners:
                    if GF.is_point_in_polygon(p, obs.vertices):
                        occupied = True
                        break
                
                # 2. Check if any vertex of the polygon is inside the cell
                if not occupied:
                    
                    for v in obs.vertices:
                        if cell_rect.collidepoint(v.x, v.y):
                            occupied = True
                            break
                
                # 3. Check edge intersection
                if not occupied:
                    for i in range(len(obs.edges)):
                        p1 = obs.vertices[obs.edges[i][0]]
                        p2 = obs.vertices[obs.edges[i][1]]
                        for j in range(4):
                            re1 = corners[j]
                            re2 = corners[(j+1)%4]
                            if GF.line_intersection(p1, p2, re1, re2):
                                occupied = True
                                break
                        if occupied: break
                
                if occupied:
                    self.occupancy_grid[r, c] = True
                    if obs_id not in self.occupancy_obsId[r, c]:
                        self.occupancy_obsId[r, c].append(obs_id)

    def MakeUndirectedGraph(self):
        if self.MapType == 0:
            print("Building Waypoint-based Navigation Graph...")
            for obstacle in self.Obstacle_list:
                if isinstance(obstacle, ObstaclesByShape):
                    node_list = obstacle.GetConvexNode(limit_deg = 45)
                    #self.node_pos_list = self.node_pos_list + node_list
                    for node in node_list:
                        self.node_pos_list, self.path_idx_dict = GF.AddNodeToUndirectedGraph(node, self.node_pos_list, self.path_idx_dict, self.CollisionDetectionByRay)
        elif self.MapType == 1:
            print("Building NavMesh-based Navigation Graph...")
            self.node_pos_list = [pygame.Vector2(rect.center) for rect in self.nav_mesh]
            self.path_idx_contant = {}

            # Build connectivity based on adjacency
            num_nodes = len(self.nav_mesh)
            for i in range(num_nodes):
                rect1 = self.nav_mesh[i]
                for j in range(i + 1, num_nodes):
                    rect2 = self.nav_mesh[j]
                    
                    # Check if rectangles are adjacent
                    # contact_edge = 0 -> rect2 is on the bottom of rect1
                    # contact_edge = 1 -> rect2 is on the left of rect1
                    # contact_edge = 2 -> rect2 is on the top of rect1
                    # contact_edge = 3 -> rect2 is on the right of rect1
                    contact_edge = -1
                    
                    # 1. Vertical adjacency (share horizontal segment)
                    if rect1.bottom == rect2.top or rect2.bottom == rect1.top:
                        # Overlap in X
                        overlap_x = max(rect1.left, rect2.left) < min(rect1.right, rect2.right)
                        if overlap_x:
                            if rect1.bottom == rect2.top:
                                contact_edge = 0
                            else:
                                contact_edge = 2
                    
                    # 2. Horizontal adjacency (share vertical segment)
                    if contact_edge == -1:
                        if rect1.left == rect2.right or rect2.left == rect1.right:
                            # Overlap in Y
                            overlap_y = max(rect1.top, rect2.top) < min(rect1.bottom, rect2.bottom)
                            if overlap_y:
                                if rect1.left == rect2.right:
                                    contact_edge = 1
                                else:
                                    contact_edge = 3
                    
                    if contact_edge != -1:
                        dist = (self.node_pos_list[i] - self.node_pos_list[j]).length()
                        
                        # Add to adjacency list for both nodes
                        if i not in self.path_idx_dict: 
                            self.path_idx_dict[i] = []
                        if j not in self.path_idx_dict: 
                            self.path_idx_dict[j] = []
                        if i not in self.path_idx_contant: 
                            self.path_idx_contant[i] = {}
                        if j not in self.path_idx_contant: 
                            self.path_idx_contant[j] = {}
                            
                        self.path_idx_dict[i].append([j, dist])
                        self.path_idx_contant[i][j] = contact_edge
                        self.path_idx_dict[j].append([i, dist])
                        self.path_idx_contant[j][i] = (contact_edge + 2) % 4
        
        # Pre-calculate node positions as a NumPy array for faster distance calculations in A*
        if self.node_pos_list:
            self.node_pos_arr = np.array([(v.x, v.y) for v in self.node_pos_list])
        else:
            self.node_pos_arr = np.array([])

    def RayWithWhiskers(self, agent : "Agent_2D", whisker_length = 100, screen = None, center = None, w = None):
        """
        One main front ray, and two short angled rays.
        
        If center not none, this function will draw debug Line

        Returns
        -------
        list[Bool], 
            A list containing:
            [is_front_ray_collision, is_left_whisker_collision, is_right_whisker_collision]
        list[HitInfo]
            A list containing:
            [front_ray_hit, Left_whisker_hit, right_whisker_hit]
        """
        isC_list = []
        hitInfo_list = []

        # If the velocity is 0, disable collision detection.
        if agent.vel2D.length_squared() == 0:
            isC_list = [False, False, False]
            hitInfo_list = [None, None, None]
            return isC_list, hitInfo_list

        ray_start = agent.pos2D

        # Front Ray
        ray_end = agent.pos2D + agent.vel2D.normalize() * 400
        isC, hitInfo = self.CollisionDetectionByRay(ray_start, ray_end)
        isC_list.append(isC)
        if isC:
            r_der = (hitInfo.hitPoint - ray_start)
            t = r_der.length() / (agent.vel2D.dot(r_der.normalize()))
            if abs(t) > 0.001:
                hitInfo.t = t
        hitInfo_list.append(hitInfo)
        if screen is not None and center is not None:
            pygame.draw.line(screen, (0,0,0), 
                                GF.to_screen(ray_start * self.global_screen_scale + center, w),
                                GF.to_screen(ray_end * self.global_screen_scale + center, w))

        # Left Whisker
        ray_end = agent.pos2D + agent.vel2D.normalize().rotate(45) * whisker_length
        isC, hitInfo = self.CollisionDetectionByRay(ray_start, ray_end)
        if isC:
            r_der = (hitInfo.hitPoint - ray_start)
            t = r_der.length() / (agent.vel2D.dot(r_der.normalize()))
            if abs(t) > 0.001:
                hitInfo.t = t
        isC_list.append(isC)
        hitInfo_list.append(hitInfo)
        if screen is not None and center is not None:
            pygame.draw.line(screen, (0,0,0), 
                                GF.to_screen(ray_start* self.global_screen_scale  + center, w),
                                GF.to_screen(ray_end* self.global_screen_scale + center, w))
        
        # Right Whisker
        ray_end = agent.pos2D + agent.vel2D.normalize().rotate(-45) * whisker_length
        isC, hitInfo = self.CollisionDetectionByRay(ray_start, ray_end)
        if isC:
            r_der = (hitInfo.hitPoint - ray_start)
            t = r_der.length() / (agent.vel2D.dot(r_der.normalize()))
            if abs(t) > 0.001:
                hitInfo.t = t
        isC_list.append(isC)
        hitInfo_list.append(hitInfo)
        if screen is not None and center is not None:
            pygame.draw.line(screen, (0,0,0), 
                                GF.to_screen(ray_start* self.global_screen_scale + center, w),
                                GF.to_screen(ray_end* self.global_screen_scale + center, w))
        
        return isC_list, hitInfo_list

    def CollisionDetectionByRay(self, ray_start, ray_end):
        """
        Collision Detection By Ray using grid spatial partitioning
        """
        isC = False
        hitInfo = None
        min_t = float('inf')
        r_vec = ray_end - ray_start
        
        # Get the obstacles to check using grid spatial partitioning
        obs_to_check = set()
        if self.occupancy_obsId is not None:
            # Grid traversal
            x0, y0 = (ray_start.x - self.min_x) / self.grid_size, (ray_start.y - self.min_y) / self.grid_size
            x1, y1 = (ray_end.x - self.min_x) / self.grid_size, (ray_end.y - self.min_y) / self.grid_size

            c, r = int(math.floor(x0)), int(math.floor(y0))
            c_end, r_end = int(math.floor(x1)), int(math.floor(y1))

            dx = x1 - x0
            dy = y1 - y0

            step_c = 1 if dx > 0 else (-1 if dx < 0 else 0)
            step_r = 1 if dy > 0 else (-1 if dy < 0 else 0)

            t_max_x = (math.floor(x0) + (1 if dx > 0 else 0) - x0) / dx if dx != 0 else float('inf')
            t_max_y = (math.floor(y0) + (1 if dy > 0 else 0) - y0) / dy if dy != 0 else float('inf')

            t_delta_x = abs(1 / dx) if dx != 0 else float('inf')
            t_delta_y = abs(1 / dy) if dy != 0 else float('inf')

            while True:
                if 0 <= r < self.rows and 0 <= c < self.cols:
                    obs_to_check.update(self.occupancy_obsId[r, c])
                
                if c == c_end and r == r_end: break
                
                if t_max_x < t_max_y:
                    if t_max_x > 1: break
                    t_max_x += t_delta_x
                    c += step_c
                else:
                    if t_max_y > 1: break
                    t_max_y += t_delta_y
                    r += step_r
                
                # Safety exit
                if not (0 <= r < self.rows and 0 <= c < self.cols) and \
                   not (0 <= r_end < self.rows and 0 <= c_end < self.cols):
                    if (step_c > 0 and c > self.cols) or (step_c < 0 and c < -1) or \
                       (step_r > 0 and r > self.rows) or (step_r < 0 and r < -1):
                        break
        else:
            obs_to_check = range(len(self.Obstacle_list))

        for obs_idx in obs_to_check:
            obstacle = self.Obstacle_list[obs_idx]
            for i, idx_pair in enumerate(obstacle.edges):
                p1 = obstacle.vertices[idx_pair[0]]
                p2 = obstacle.vertices[idx_pair[1]]

                s = p2 - p1
                cross = r_vec.x * s.y - r_vec.y * s.x
                if abs(cross) < 1e-6: continue

                diff = p1 - ray_start
                # t * r - u * s = diff
                # cross(t*r - u*s, s) = cross(diff, s)
                # t * cross(r, s) - u * cross(s, s) = cross(diff, s)
                # t = cross(diff, s) / cross(r, s)
                # u = cross(diff, t) / cross(r, s)
                t = (diff.x * s.y - diff.y * s.x) / cross
                u = (diff.x * r_vec.y - diff.y * r_vec.x) / cross

                # Determine if the intersection point is within the range of the two line segments
                # t in [0, 1] indicates it's on the Agent's predicted path
                # u in [0, 1] indicates it's on the edge of the obstacle
                if 0 <= t <= 1 and 0 <= u <= 1:
                    if t < min_t:
                        min_t = t
                        closest_hit_point = ray_start + t * r_vec
                        current_dist = t * r_vec.length()
                        hitInfo = HitInfo(ray_start = ray_start, ray_end = ray_end, 
                                          hitPoint = closest_hit_point, hitNormal = obstacle.normals[i], hitDistance = current_dist)
                        isC = True

        return isC, hitInfo

    def HandleCollision(self, agent : "Agent_2D", restitution=0.5):
        """
        When the agent touches the wall, bounce it away.
        """
        for obstacle in self.Obstacle_list:
            for i, idx_pair in enumerate(obstacle.edges):
                p1 = obstacle.vertices[idx_pair[0]]
                p2 = obstacle.vertices[idx_pair[1]]
                normal = obstacle.normals[i]

                closest_point = GF.FindTheDistanceBetweenPointAndPath(p1, p2, agent.pos2D)

                agent_to_line = agent.pos2D - closest_point
                distance = agent_to_line.length()

                # Check collision (distance < radius).
                if distance < agent.radius:
                    if distance > 0.0001:
                        collision_normal = agent_to_line.normalize()
                    else:
                        collision_normal = obstacle.normals[i]

                    overlap = agent.radius - distance
                    
                    # Adjust agent position
                    agent.pos2D += normal * overlap
                    agent.obstacle_collision_count += 1

                    # Velocity bounce
                    v_dot_n = agent.vel2D.dot(collision_normal)
                    agent.vel2D = agent.vel2D - (1 + restitution) * v_dot_n * collision_normal
                    agent.acc2D *= 0

    def check_obstacle_collision(self, agent : "Agent_2D"):
        """
        Detect whether the Agent will collide with the edge of a polygonal obstacle in the near future.
        """
 
        ray_start = agent.pos2D
        ray_end = agent.pos2D + agent.vel2D.normalize() * 4000
        isC, closest_hit_point = self.CollisionDetectionByRay(ray_start, ray_end)

        return isC, closest_hit_point

    def GenerateNavMesh(self):
        """
        Generates a Navigation Mesh using the precomputed occupancy_grid,
        merging free adjacent cells into larger rectangles.
        """
        if self.occupancy_grid is None:
            print("Warning: No occupancy grid initialized. Call LoadMapFile first.")
            self.nav_mesh = []
            return

        print("Generating NavMesh (Optimized)...")
        
        # Greedy Rectangle Merging
        self.nav_mesh = []
        visited = np.zeros_like(self.occupancy_grid, dtype=bool)
        for r in range(self.rows):
            for c in range(self.cols):
                if not self.occupancy_grid[r, c] and not visited[r, c]:
                    # Find maximum width for the current free cell
                    w = 0
                    while c + w < self.cols and not self.occupancy_grid[r, c+w] and not visited[r, c+w]:
                        w += 1
                          
                    # Find maximum height for this row-width
                    h = 1
                    while r+h < self.rows:
                        grid_slice = self.occupancy_grid[r+h, c:c+w]
                        visited_slice = visited[r+h, c:c+w]

                        if np.any(grid_slice) or np.any(visited_slice):
                            break

                        h += 1

                    # Add optimized rectangle to the NavMesh
                    self.nav_mesh.append(pygame.Rect(self.min_x + c * self.grid_size, 
                                                     self.min_y + r * self.grid_size, 
                                                     w * self.grid_size, 
                                                     h * self.grid_size))
                    
                    # Mark merged cells as visited
                    visited[r:r+h, c:c+w] = True
        
        print(f"NavMesh generated with {len(self.nav_mesh)} rectangles.")