

import sys
import PyQt5.QtWidgets as QtWidgets

from MainCore import Game

class Q1(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)

        layout = QtWidgets.QVBoxLayout(self)

        # === Environment settings ===
        envGroupBox = QtWidgets.QGroupBox("Environment settings")
        layout.addWidget(envGroupBox)
        env_layout = QtWidgets.QGridLayout()
        envGroupBox.setLayout(env_layout)

        # screen size
        env_layout.addWidget(QtWidgets.QLabel("Width:"), 0, 0)
        self.screenWidth = QtWidgets.QSpinBox()
        self.screenWidth.setRange(800, 2560)
        self.screenWidth.setValue(1600)
        env_layout.addWidget(self.screenWidth, 0, 1)

        env_layout.addWidget(QtWidgets.QLabel("Height:"), 0, 2)
        self.screenHeight = QtWidgets.QSpinBox()
        self.screenHeight.setRange(600, 1440)
        self.screenHeight.setValue(900)
        env_layout.addWidget(self.screenHeight, 0, 3)

        # Map
        env_layout.addWidget(QtWidgets.QLabel("Map:"), 1, 0)
        self.Map = QtWidgets.QComboBox()
        self.Map.addItems(["Map 1", "Map 2", "Map 3"])
        self.Map.setCurrentIndex(0)
        env_layout.addWidget(self.Map, 1, 1, 1, 3)

        # Map Type
        env_layout.addWidget(QtWidgets.QLabel("Map Type:"), 2, 0)
        self.MapType = QtWidgets.QComboBox()
        self.MapType.addItems(["0: Waypoint", "1: NavMesh"])
        self.MapType.setCurrentIndex(1)
        env_layout.addWidget(self.MapType, 2, 1, 1, 3)

        # Show NavMesh
        self.ShowNavMesh = QtWidgets.QCheckBox("Show NavMesh")
        self.ShowNavMesh.setChecked(True)
        env_layout.addWidget(self.ShowNavMesh, 3, 0, 1, 4)

        # Show Undirected Graph
        self.ShowUndirectedGraph = QtWidgets.QCheckBox("Show Undirected Graph")
        self.ShowUndirectedGraph.setChecked(True)
        env_layout.addWidget(self.ShowUndirectedGraph, 4, 0, 1, 4)

        # === Pathfinding settings ===
        aiGroupBox = QtWidgets.QGroupBox("Pathfinding settings")
        layout.addWidget(aiGroupBox)
        ai_layout = QtWidgets.QGridLayout()
        aiGroupBox.setLayout(ai_layout)

        # Pathfinding Type
        ai_layout.addWidget(QtWidgets.QLabel("Pathfinding:"), 0, 0)
        self.PathfindingType = QtWidgets.QComboBox()
        self.PathfindingType.addItems(["0: Dijkstra", "1: A*"])
        self.PathfindingType.setCurrentIndex(1)
        ai_layout.addWidget(self.PathfindingType, 0, 1)

        # AStar Heuristic Type
        ai_layout.addWidget(QtWidgets.QLabel("A* Heuristic:"), 1, 0)
        self.AStarHeuristicType = QtWidgets.QComboBox()
        self.AStarHeuristicType.addItems(["0: Euclidean", "1: Manhattan", "2: Octile", "3: Octile + Penalty"])
        self.AStarHeuristicType.setCurrentIndex(3)
        ai_layout.addWidget(self.AStarHeuristicType, 1, 1)

        # Path Following Type
        ai_layout.addWidget(QtWidgets.QLabel("Path Following:"), 2, 0)
        self.PathFollowingType = QtWidgets.QComboBox()
        self.PathFollowingType.addItems(["0: Node point", "1: Look-ahead"])
        self.PathFollowingType.setCurrentIndex(1)
        ai_layout.addWidget(self.PathFollowingType, 2, 1)

        self.PathFindingEveryFrame = QtWidgets.QCheckBox("Pathfinding Every Frame")
        self.PathFindingEveryFrame.setChecked(False)
        ai_layout.addWidget(self.PathFindingEveryFrame, 3, 0)

        # === Keyboard Control ===
        self.KeyBoardControl = QtWidgets.QCheckBox("Is KeyBoard Control")
        self.KeyBoardControl.setChecked(False)
        layout.addWidget(self.KeyBoardControl)

        # === Start Game ===
        self.exec_button = QtWidgets.QPushButton("Start Game")
        self.exec_button.clicked.connect(self.run_selected)
        layout.addWidget(self.exec_button)


    def run_selected(self):
        game = Game(KeyBoardControl = self.KeyBoardControl.isChecked(),
                    Map = self.Map.currentIndex(),
                    MapType = self.MapType.currentIndex(),
                    PathFindingType = self.PathfindingType.currentIndex(),
                    AStarHeuristicType = self.AStarHeuristicType.currentIndex(),
                    PathFollowingType = self.PathFollowingType.currentIndex(),
                    ShowNavMesh = self.ShowNavMesh.isChecked(),
                    ShowUndirectedGraph = self.ShowUndirectedGraph.isChecked(),
                    PathFindingEveryFrame = self.PathFindingEveryFrame.isChecked(),
                    screen_width = self.screenWidth.value(),
                    screen_height = self.screenHeight.value()
                    )
        game.Start()

class MyGame(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Game")
        self.setGeometry(100, 100, 300, 200)

        self.q1_widget = Q1()
        self.setCentralWidget(self.q1_widget)


app = QtWidgets.QApplication(sys.argv)
window = MyGame()
window.show()
sys.exit(app.exec_())