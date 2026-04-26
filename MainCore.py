import pygame
import sys
import numpy as np
import time


import Assets.GameFunction as GF
from Assets.AgentScript import Agent_2D, AgentController
from Assets.MapScript import MapObstacle

# https://www.famous1993.com.tw/tech/tech1016.html


class Game():
    def __init__(self, KeyBoardControl = False, Map = 0, MapType = 1, PathFindingType = 1, AStarHeuristicType = 3, 
                        PathFollowingType = 1, ShowNavMesh = True, ShowUndirectedGraph = True, PathFindingEveryFrame = False, 
                        screen_width = 1600, screen_height = 900):
        np.random.seed(42)

        # Control variables for game settings
        # If True, the target position can be controlled by arrow keys, and the camera will follow the target. If False, the camera will follow the Main Agent.
        self.KeyBoardControl = KeyBoardControl 
        # If True, obstacles will be added into the game.
        self.AgentObstacleDetection = True
        # If True, an Attendant Agent will be added into the game, which will pursue the Main Agent and Evade if too close to it. 
        self.AddAttendantAgent = True


        self.Map = Map

        # AStar based on NavMesh or not.
        # 0: waypoint, 1: NavMesh
        self.MapType = MapType

        # Path Finding based on AStar or Dijkstra's algorithm.
        # 0: AStar
        # 1: Dijkstra's algorithm
        self.PathFindingType = PathFindingType

        # Path Following based on AStar.
        # 0: Direct follow the node point on AStar path.
        # 1: Based on the nearest edge on AStar path.
        self.PathFollowingType = PathFollowingType 

        # Show NavMesh or not.
        self.ShowNavMesh = ShowNavMesh and self.MapType == 1
        self.ShowUndirectedGraph = ShowUndirectedGraph

        # PathFinding Every Frame or not.
        self.PathFindingEveryFrame = PathFindingEveryFrame

        # Type of Heuristic in AStar
        self.AStarHeuristicType = AStarHeuristicType

        # Initialize pygame (must be called before using any pygame functions)
        pygame.init()

        # Set the window title
        pygame.display.set_caption("Game")

        self.screen_width = screen_width
        self.screen_height = screen_height

        # Create the game window 
        self.screen = pygame.display.set_mode((self.screen_width, self.screen_height))
        self.screen_center = pygame.Vector2(self.screen_width//2, self.screen_height//2)

        # Create a clock object to control the frame rate
        self.clock = pygame.time.Clock()

        # Create a font object for rendering text
        self.font = pygame.font.SysFont(["consolas", "monaco", "monospace"], 24)
        self.HUD_font = pygame.font.SysFont(["consolas", "monaco", "monospace"], 16)
        

        # Add agents into this game
        self.AgentController = AgentController(num_of_agent = 1, AStarHeuristicType = self.AStarHeuristicType,
            PathFollowingType = self.PathFollowingType, isDijkstrasAlgorithm = self.PathFindingType == 0,
            PathFindingEveryFrame = self.PathFindingEveryFrame)

        # Map
        self.MapObstacle = MapObstacle(Map = self.Map, MapType = self.MapType)

        # Init camera position.
        self.camera_position = pygame.Vector2(0,0)
        
        # Background grid image.
        self.background = pygame.image.load("./Img/grid_1000x1000.png").convert_alpha()   # size: 1000 x 1000

        # Time per frame.
        self.delta_time = 1/60

        # Record number of frames passed since of start the game.
        self.total_frame_passed = 0

        # Record total score. (Torching the target will add 1 score)
        # If score reaches 100, the game will end.
        self.total_score = 0
        self.now_time = self.total_score * self.delta_time
        self.record_reached_target_time_list = [self.now_time]

        # Agent will seek this position.
        self.target_position = pygame.Vector2(1800,1800)
        self.Set_target()

        # Swamp, which will make the Main Agent flee from it.
        # The position of Swamp will be added when the Main Agent torches the target.
        self.Swamp_list = []

        self.global_screen_scale = 0.5
        self.background_bg = pygame.transform.smoothscale(self.background, (1000*self.global_screen_scale, 1000*self.global_screen_scale))

        # Use for degub
        self.AStar_Loops = 0

        # Slider for global_screen_scale
        self.slider_rect = pygame.Rect(self.screen_width // 2 - 100, 20, 200, 10)
        self.slider_dragging = False

        # Performance monitoring
        self.show_performance = False
        self.perf_stats = {}
        self.perf_stats_max = {}
        
    def Set_target(self):
        '''
        Set the target as the goal of the Main Agent, and the target will be reset when the Main Agent torches it.
        '''

        # Don't spawn inside obstacles.
        if self.Map == 0:
            target_id = np.random.randint(1,9)
            target = pygame.Vector2((target_id // 3 - 1) * 1000 , (target_id % 3 - 1) * 1000)
        elif self.Map == 1:
            if self.total_score % 2 == 0:
                target = pygame.Vector2(1800,0)
            else:
                target = pygame.Vector2(0,0) 
        elif self.Map == 2:
            if self.total_score % 2 == 0:
                target = pygame.Vector2(1800,1800)
            else:
                target = pygame.Vector2(-1800,-1800) 
        self.target_position = pygame.Vector2(target[0], target[1])

    def Add_Swamp(self):
        '''
        Add the Swamp to make the Main Agent flee from it
        '''

        rd_position = np.random.randn(2) * 500
        flee_target = pygame.Vector2(rd_position[0], rd_position[1])
        self.Swamp_list.append(flee_target)
        
    def Start(self):
        """
        Start the game. \n
        Press Z to Off/On keyboard control. \n 
        Press X to Add/Remove obstacles. \n 
        Press C to Off/On obstacle detection. \n 
        Press V to Add/Remove Attendant Agent.
        """
        # Control variable for the main loop
        running = True

        while running:    
            # Handle events (e.g., window close)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

                # Keys for toggling features
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_z:
                        self.KeyBoardControl = not self.KeyBoardControl
                    if event.key == pygame.K_n:
                        self.ShowNavMesh = not self.ShowNavMesh
                    if event.key == pygame.K_m:
                        self.ShowUndirectedGraph = not self.ShowUndirectedGraph
                    if event.key == pygame.K_TAB:
                        self.show_performance = not self.show_performance
                
                if event.type == pygame.MOUSEBUTTONDOWN:
                    if pygame.Rect(self.slider_rect.x - 10, self.slider_rect.y - 10, self.slider_rect.width + 20, self.slider_rect.height + 20).collidepoint(event.pos):
                        self.slider_dragging = True
                        self.update_slider(event.pos)
                
                if event.type == pygame.MOUSEBUTTONUP:
                    self.slider_dragging = False
                
                if event.type == pygame.MOUSEMOTION:
                    if self.slider_dragging:
                        self.update_slider(event.pos)

            # --- 1. Draw background, colliders, target, swamp and agents. ---
            t0 = time.perf_counter()
            self.DrawAll()
            self.perf_stats['DrawAll'] = (time.perf_counter() - t0) * 1000

            # --- 2. Handles the agent movement, and collision detection. ---
            # Update the agent movement, and collision detection
            t0 = time.perf_counter()
            self.AgentController.AgentMovement(target = self.target_position, 
                                               Swamp_list = self.Swamp_list, 
                                               MapObstacleC = self.MapObstacle,
                                               isObstacleDetection = self.AgentObstacleDetection,
                                               isAttendantAgent = self.AddAttendantAgent)
            self.perf_stats['AgentMovement'] = (time.perf_counter() - t0) * 1000
            for key, value in self.AgentController.movement_stats.items():
                self.perf_stats[f"  - {key}"] = value
            
            t0 = time.perf_counter()
            self.AgentController.Update(self.delta_time)
            self.perf_stats['AgentUpdate'] = (time.perf_counter() - t0) * 1000
            
            t0 = time.perf_counter()
            self.AgentController.ObstacleCollision(self.MapObstacle)
            self.perf_stats['ObstacleCollision'] = (time.perf_counter() - t0) * 1000


            # --- 3. Draw debug items. (collision, direction, velocity arrow, acceleration arrow) ---
            t0 = time.perf_counter()
            self.DrawDebug()
            self.perf_stats['DrawDebug'] = (time.perf_counter() - t0) * 1000

            # --- 4. Handles keyboard input and HUD. ---
            # Keyboard Detection to target movement and set camera position.
            t0 = time.perf_counter()
            self.KeyBoardDetectionAndSetCamera()
            self.perf_stats['KeyBoardCam'] = (time.perf_counter() - t0) * 1000

            # Draw the HUD(Head-Up Display about agent's position, velocity and acceleration)
            t0 = time.perf_counter()
            self.DrawHUD()
            self.perf_stats['DrawHUD'] = (time.perf_counter() - t0) * 1000
            
            if self.show_performance:
                # Update max stats
                for key, value in self.perf_stats.items():
                    if value > self.perf_stats_max.get(key, 0):
                        self.perf_stats_max[key] = value
                self.DrawPerformanceHUD()

            self.DrawSlider()

            # Update the display (render everything to the screen)
            pygame.display.flip()

            # Limit the frame rate to 60 FPS
            self.total_frame_passed += 1
            self.clock.tick(60)
            self.now_time = self.total_frame_passed * self.delta_time

        # Clean up and exit
        pygame.quit()
        #sys.exit()

    def to_screen(self, pos):
        pos = (pos - self.camera_position) * self.global_screen_scale + self.screen_center 
        return pygame.Vector2(pos.x, self.screen_height - pos.y)

    def DrawAll(self):
        # Draw the background.
        self.DrawBackground()

        # Draw the obstacle
        self.DrawObstacle()

        # Draw the Target and Swamps
        self.DrawTargetAndSwamp()

        # Draw a circle at the Agent's position
        self.DrawAgent()

        # Draw NavMesh
        self.MapObstacle.global_screen_scale = self.global_screen_scale
        self.AStar_Loops = self.AgentController.MainAgent[0].AStar_Loop

        if self.ShowNavMesh and self.MapType == 1:
            self.DrawNavMesh()

        if self.ShowUndirectedGraph:
            self.DebugUndirectedGraph()

        # Draw the Path
        agent = self.AgentController.MainAgent[0]
        if len(agent.target_list) != 0:
            for i in range(1, len(agent.target_list)-1):
                pygame.draw.line(self.screen, (255,125,125), self.to_screen(agent.target_list[i-1]), self.to_screen(agent.target_list[i]), width=3)
            if len(agent.target_list) > 1:
                pygame.draw.line(self.screen, (255,125,125), self.to_screen(agent.target_list[-2]), self.to_screen(self.target_position), width=3)
            else:
                pygame.draw.line(self.screen, (255,125,125), self.to_screen(agent.target_list[-1]), self.to_screen(self.target_position), width=3)
            pygame.draw.line(self.screen, (255,125,125), self.to_screen(agent.pos2D), self.to_screen(agent.target_now), width=2)
            pygame.draw.circle(self.screen, (128, 128, 0), self.to_screen(agent.target_now), radius=int(10*self.global_screen_scale))

    def DrawDebug(self):
        # Draw the Agent's state. (direction and trajectory) 
        self.AgentStateDraw(self.AgentController.MainAgent)

        # If Main Agent torches the target, the target's position will be reset.
        self.CheckTarget(self.AgentController.MainAgent)


        # Debugging the agent's obstacle detection with rays and whiskers.
        self.DrawDebugRayWithWhiskers()

    def DrawBackground(self):
        """
        fill the screen
        """
        self.screen.fill((128, 255, 255))

        LD = self.camera_position - self.screen_center / self.global_screen_scale
        LeftDown = np.floor(LD / 1000).astype(np.int32)
        RightUp = np.floor((LD + np.array([self.screen_width/self.global_screen_scale, self.screen_height/self.global_screen_scale])) / 1000).astype(np.int32)
        grid_points = [pygame.Vector2(x, y) for x in range(LeftDown[0], RightUp[0]+1) for y in range(LeftDown[1], RightUp[1]+1)]

        for i in range(len(grid_points)):
            self.screen.blit(self.background_bg, self.to_screen(1000 * grid_points[i] - pygame.Vector2(0, -1000)))

    def DrawObstacle(self):
        """
        Draw the Obstacle in the screen
        """
        for obstacle in self.MapObstacle.Obstacle_list:
            points_in_screen = [self.to_screen(obstacle.vertices[obstacle.edges[i][0]]) for i in range(len(obstacle.edges))]
            pygame.draw.polygon(self.screen, obstacle.color, points_in_screen)
        
    def DrawTargetAndSwamp(self):
        """
        Draw target and swamp.
        """
        # Draw a circle at the Swamp position
        for p in self.Swamp_list:
            pygame.draw.circle(self.screen, (0, 128, 128), self.to_screen(p), 10 * self.global_screen_scale)

        # Draw a circle at the target position
        pygame.draw.circle(self.screen, (128, 128, 0), self.to_screen(self.target_position), 20 * self.global_screen_scale)
        pygame.draw.line(self.screen, (128, 128, 128), self.to_screen(self.target_position), self.to_screen(self.AgentController.MainAgent[0].pos2D),)

    def DrawAgent(self):
        """
        Draw agents
        """
        if self.AddAttendantAgent:
            for agent in self.AgentController.AttendantAgent:
                pygame.draw.circle(self.screen, agent.color, self.to_screen(agent.pos2D), int(agent.radius*self.global_screen_scale))
            
        for agent in self.AgentController.MainAgent:
            pygame.draw.circle(self.screen, agent.color, self.to_screen(agent.pos2D), int(agent.radius*self.global_screen_scale))

    def MultiAgentCollisionDebugging(self, agent_1 : Agent_2D, agent_2 : Agent_2D):
        """
        Debugging whether a collision will occur in the future
        """
        isCollision, collision_info = self.AgentController.FutureAgentsCollisionDebugger(agent_1, agent_2)
        if isCollision == True:
            agent_1_c_pos, agent_2_c_pos, t = collision_info[0], collision_info[1], collision_info[2]
            pygame.draw.line(self.screen, (0,0,0),  self.to_screen(agent_1.pos2D), self.to_screen(agent_1_c_pos))
            pygame.draw.circle(self.screen, agent_1.color, self.to_screen(agent_1_c_pos), int(agent_1.radius*self.global_screen_scale), width=2)
            pygame.draw.line(self.screen, (0,0,0), self.to_screen(agent_2.pos2D), self.to_screen(agent_2_c_pos))
            pygame.draw.circle(self.screen, agent_2.color, self.to_screen(agent_2_c_pos), int(agent_2.radius*self.global_screen_scale), width=2)
        else:
            #print(agent_1.pos2D, agent_1.vel2D)
            pygame.draw.line(self.screen, (0,0,0), self.to_screen(agent_1.pos2D),
                                self.to_screen(agent_1.pos2D + agent_1.vel2D * 3000))
            pygame.draw.line(self.screen, (0,0,0), self.to_screen(agent_2.pos2D),
                                self.to_screen(agent_2.pos2D + agent_2.vel2D * 3000))
    
    def AgentStateDraw(self, agent_list : list[Agent_2D]):
        """
        Draw arrow about agent's velocity and acceleration, and trajectory of agent
        """
        for agent in agent_list:
            screen_pos = agent.pos2D

            # acceleration arrow
            arrow_start = self.to_screen(screen_pos)
            arrow_end = self.to_screen(screen_pos + 200 * agent.acc2D / 1000)
            GF.draw_arrow(self.screen, start=arrow_start, end=arrow_end, color=(0, 0, 255))
            
            # velocity arrow
            arrow_start = self.to_screen(screen_pos)
            arrow_end = self.to_screen(screen_pos + 200 * agent.vel2D / 1000)
            GF.draw_arrow(self.screen, start=arrow_start, end=arrow_end, color=(255, 0, 0))

            # agent trajectory
            # Draw afterimages (dots)
            for i, p in enumerate(agent.history_position):
                # dot radius
                radius = int((i + 1) / len(agent.history_position) * 5) # Older dot more smaller
                
                # dot position
                draw_position = self.to_screen(p) - pygame.Vector2(radius, radius)

                # draw dot
                temp_s = pygame.Surface((radius*2, radius*2), pygame.SRCALPHA)
                pygame.draw.circle(temp_s, agent.color, (radius, radius), int(radius*self.global_screen_scale))
                self.screen.blit(temp_s, draw_position)
    
    def CheckTarget(self, agent_list):
        """
        Check if the main agent touches the target.
        """
        for agent in agent_list:
            if np.linalg.norm(self.target_position - agent.pos2D) < 30:
                self.total_score += 1
                self.record_reached_target_time_list.append(self.now_time)

                if self.total_score == 10:
                    main_agent = self.AgentController.MainAgent[0]
                    print(f"--- Target reached 10 times ---")
                    print(f"Total distance: {main_agent.total_distance:.2f} px")
                    print(f"Total time: {self.now_time:.2f} s")
                    print(f"Obstacle collisions: {main_agent.obstacle_collision_count}")
                    print(f"-------------------------------")

                if self.total_score >= 100:
                    print("Time Passed:", self.now_time)
                    pygame.quit()
                    #sys.exit()

                self.AgentController.MainAgent[0].target_list = []
                self.Set_target()
                self.Add_Swamp()
                
    def DrawDebugRayWithWhiskers(self):
        isC_list, hitInfo_list_list = self.MapObstacle.RayWithWhiskers(self.AgentController.MainAgent[0], 
                                                                            screen = self.screen, 
                                                                            center = self.screen_center - self.camera_position * self.global_screen_scale, 
                                                                            w = self.screen_height)
        for i, isC in enumerate(isC_list):
            if isC == True:
                pygame.draw.circle(self.screen, self.AgentController.MainAgent[0].color, 
                                self.to_screen(hitInfo_list_list[i].hitPoint), radius=int(10 * self.global_screen_scale), width=2)
    
    def DebugUndirectedGraph(self):
        """
            retuen number of loops in the A Star algorithm
        """
        for key in self.MapObstacle.path_idx_dict.keys():
            values = self.MapObstacle.path_idx_dict[key]
            for value in values:
                pygame.draw.line(self.screen, (200, 200, 200), self.to_screen(self.MapObstacle.node_pos_list[key]), 
                                                        self.to_screen(self.MapObstacle.node_pos_list[value[0]]))
        
        for it in self.MapObstacle.node_pos_list:
            pygame.draw.circle(self.screen, (0,0,0), self.to_screen(it), radius=int(5*self.global_screen_scale))

    def KeyBoardDetectionAndSetCamera(self):
        """
        If self.KeyBoardControl is True, the target position can be controlled by arrow keys, and the camera will follow the target. \n
        If self.KeyBoardControl is False, the camera will follow the Main Agent.
        """
        # Get current keyboard state (continuous input)
        keys = pygame.key.get_pressed()

        if self.KeyBoardControl:
            # Update position based on arrow key input
            speed = 400
            direction = pygame.Vector2(0, 0)
            if keys[pygame.K_LEFT]:
                direction.x -= 1
            if keys[pygame.K_RIGHT]:
                direction.x += 1
            if keys[pygame.K_UP]:
                direction.y += 1
            if keys[pygame.K_DOWN]:
                direction.y -= 1
            if direction.length_squared() != 0:
                self.target_position += direction.normalize() * speed * self.delta_time
            # Set the camera position to follow the target
            self.camera_position = self.target_position
        else:
            # Set the camera position to follow the Main Agent
            self.camera_position = self.AgentController.MainAgent[0].pos2D

    def DrawNavMesh(self):
        """
        Visualize the Navigation Mesh (free space rectangles)
        """
        if not self.MapObstacle.nav_mesh:
            return

        for rect in self.MapObstacle.nav_mesh:
            # Get screen coordinates for the top-left corner
            # In your world, Y grows upwards. 
            # So top-left in screen corresponds to (left, top + height) in world coordinates.
            world_top_left = pygame.Vector2(rect.left, rect.top + rect.height)
            screen_pos = self.to_screen(world_top_left)
            
            width = rect.width * self.global_screen_scale
            height = rect.height * self.global_screen_scale
            
            # Create a semi-transparent surface
            nav_surf = pygame.Surface((max(1, int(width)), max(1, int(height))), pygame.SRCALPHA)
            nav_surf.fill((0, 255, 0, 50)) # Light green with transparency
            self.screen.blit(nav_surf, (screen_pos.x, screen_pos.y))
            pygame.draw.rect(self.screen, (0, 100, 0), (screen_pos.x, screen_pos.y, width, height), 1)

    def DrawHUD(self):
        """
        Draw the HUD(Head-Up Display) about main agent's velocity and acceleration
        """
        agent = self.AgentController.MainAgent[0]
        vel = agent.get_velocity()
        acc = agent.get_acceleration()
        fps = self.clock.get_fps()

        EdgeCost = 0
        for it in self.AgentController.MainAgent:
            if len(it.target_list) == 0:
                continue
            EdgeCost += (it.pos2D - it.target_list[0]).length()
            for i in range(len(it.target_list)-1):
                EdgeCost += (it.target_list[i] - it.target_list[i+1]).length()

        texts = [
                f"FPS: {int(fps)}",
                f"Vel: {' ' * (5-len(str(vel)))} {int(vel)} px/s",
                f"Acc: {' ' * (5-len(str(acc)))} {int(acc)} px/s^2",
                f"Pos: ({int(agent.pos2D.x)}, {int(agent.pos2D.y)})",
                f"Score: {self.total_score}",
                f"Time: {self.now_time:.2f} s",
                f"PathFindingLoops: {self.AStar_Loops}",
                f"EdgeCost: {int(EdgeCost)}",
                ]
        
        max_HUD_len = 0
        for it in texts:
            max_HUD_len = max_HUD_len if max_HUD_len > len(it) else len(it)

        overlay = pygame.Surface((10*max_HUD_len, 5+25*len(texts)), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 150))
        self.screen.blit(overlay, (10, 10))

        for i, it in enumerate(texts):
            text_surf = self.HUD_font.render(it, True, (255, 255, 255))
            self.screen.blit(text_surf, (20, 18 + i * 25))
       
    def DrawPerformanceHUD(self):
        """
        Draw performance statistics when TAB is pressed
        """
        texts = ["--- Performance (ms) ---"]
        for key, value in self.perf_stats.items():
            max_val = self.perf_stats_max.get(key, 0)
            texts.append(f"{key:18}: {value:6.2f} (max: {max_val:6.2f})")
        
        max_len = 0
        for it in texts:
            max_len = max(max_len, len(it))

        overlay = pygame.Surface((12 * max_len, 10 + 25 * len(texts)), pygame.SRCALPHA)
        overlay.fill((0, 0, 50, 180))
        self.screen.blit(overlay, (self.screen_width - 10 * max_len + 10, 10))

        for i, it in enumerate(texts):
            text_surf = self.HUD_font.render(it, True, (255, 255, 255))
            self.screen.blit(text_surf, (self.screen_width - 10 * max_len + 20, 18 + i * 25))

    def update_slider(self, mouse_pos):
        rel_x = max(0, min(mouse_pos[0] - self.slider_rect.x, self.slider_rect.width))
        new_scale = 0.25 + (rel_x / self.slider_rect.width) * 0.75
        if abs(new_scale - self.global_screen_scale) > 0.01:
            self.global_screen_scale = new_scale
            # Regenerate background
            self.background_bg = pygame.transform.smoothscale(self.background, (int(1000*self.global_screen_scale), int(1000*self.global_screen_scale)))

    def DrawSlider(self):
        # Draw background bar shadow
        pygame.draw.rect(self.screen, (50, 50, 50), self.slider_rect.move(0, 2), border_radius=5)
        # Draw background bar
        pygame.draw.rect(self.screen, (100, 100, 100), self.slider_rect, border_radius=5)
        
        # Calculate handle position
        # global_screen_scale: 1 -> left, 3 -> right
        handle_x = self.slider_rect.x + (self.global_screen_scale - 0.25) / 0.75 * self.slider_rect.width
        handle_pos = (int(handle_x), self.slider_rect.centery)
        
        # Draw handle with a small glow/shadow
        pygame.draw.circle(self.screen, (0, 0, 0, 100), (handle_pos[0], handle_pos[1] + 2), 12)
        pygame.draw.circle(self.screen, (255, 255, 255), handle_pos, 10)
        pygame.draw.circle(self.screen, (0, 120, 255), handle_pos, 8)
        
        # Draw label
        label = self.HUD_font.render(f"Zoom: {self.global_screen_scale:.2f}x", True, (255, 255, 255))
        # Draw label shadow
        label_shadow = self.HUD_font.render(f"Zoom: {self.global_screen_scale:.2f}x", True, (0, 0, 0))
        self.screen.blit(label_shadow, (self.slider_rect.right + 22, self.slider_rect.y - 3))
        self.screen.blit(label, (self.slider_rect.right + 20, self.slider_rect.y - 5))

if __name__ == '__main__':
    game = Game()
    game.Start()