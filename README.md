# Assignment 2

![image](https://github.com/Wattgo-Real/AIForGame_Assignment_2/blob/main/Img/GameScreen.png)

## Environment and Dependencies

This game was made using Python 3.11.15.

Dependencies
* numpy == 2.4.3
* matplotlib == 3.10.8
* PyQt5 == 5.15.11
* pygame == 2.6.1

## Installation steps

```
git clone https://github.com/Wattgo-Real/AIForGame_Assignment_2
cd AIForGame_Assignment_2
pip install -r requirements.txt
```

## Run Command
If you want to adjust game settings. Run:

```
python Start.py
```

If you just want to open the game directly. Run:

```
python MainCore.py
```

## Settings

![image](https://github.com/Wattgo-Real/AIForGame_Assignment_2/blob/main/Img/GameSetting.png)

• Environment settings

    Width: (The initial setting is 1600.)
    Height: (The initial setting is 900.)

    Map: (The initial setting is Map 1. Options: Map 1, Map 2, Map 3)

    Map Type: (The initial setting is Waypoint. Options: Waypoint, NavMesh)

    ShowNavMesh: (The initial setting is false.)

    ShowUndirectedGraph: (The initial setting is false.)

• Pathfinding settings

    Pathfinding: (The initial setting is Dijkstra. Options: Dijkstra, A*)

    A* Heuristic: (The initial setting is Euclidean. Options: Euclidean, Manhattan, Octile, Octile + Penalty)

    Path Following: (The initial setting is Look-ahead. Options: Node point, Look-ahead)

    Pathfinding Every Frame (The initial setting is false)

• IsKeyBoardControl (The initial setting is false)


## Controls
The game includes the following toggle sitting.

• IsKeyBoardControl (The initial setting is false. Switch: Key Z)

    If True, the target position can be controlled by arrow keys, and the camera will follow the target. If False, the camera will follow the Main Agent.

• ShowNavMesh (The initial setting is false. Switch Key: N)

    If True and in the navigation mesh type, navigation mesh will draw in the screen.

• ShowUndirectedGraph (The initial setting is false. Switch Key: M)

    If True, undirected graph will draw in the screen.
    
• DrawPerformanceHUD(The initial setting is false. Switch Key: TAB)

    If True, up right will show the cost of each part of code, including draw screen, draw HUD, agent (update, path finding, collision), obstacle collision, draw debug.


## Description of Available Demo Scenarios

1. Compare different heuristic
    • Use this fixed setting

        Map 1, Look-ahead, 
        Pathfinding: A*

    • Compare time cost of Euclidean, Manhattan, Octile, Octile + Penalty
    • The purpose is to study the effect of different heuristic in A* pathfinding algorithm.

2. Compare different Map Representation

    • Use this fixed setting

        Map 1, Look-ahead
        Pathfinding: A*

    • The primary focus is on the time required to construct map, the number of nodes, the number of paths, and the time to find path by the A* algorithm in both map representation approaches.
    • The purpose is to study the effect of different Map Representation in A* pathfinding algorithm.

3. Obstacles Test

    • Use this fixed setting

        A* (Octile)
        Pathfinding: A* Heuristic (Octile)
        

    • I designed three maps to evaluate different path-following methods, measuring the time for the Main Agent to reach the target 10 times, the total distance traveled, and the number of obstacle collisions.


