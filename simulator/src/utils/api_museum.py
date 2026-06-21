import dataclasses
import itertools
import math
import sys
import os
import time
import warnings
from enum import Enum, auto
from typing import List, Optional, Set, Tuple, Union, Any

import carla
import more_itertools
import numpy as np
from loguru import logger
from simple_pid import PID
from PIL.Image import Image
from sympy.geometry import Point, Polygon
from utils.depth import DepthCamera
# from utils.detector import Detector
# from utils.detector_dino import DinoDetector as Detector
# from utils.lidar import LidarSensor
from utils.rgb import RGBCamera

INTERSECTION_THRESH = 75
ONE_STEP = 0.5 # The distance to move forward in one step.
INTERSECTION_TRACKING_DISTANCE_THRESHOLD = 5 #meters. The distance threshold for tracking intersections. If the distance between two intersections is less than this threshold, they are considered to be the same intersection.


class Direction(Enum):
    FORWARD = auto()
    BACK = auto()
    LEFT = auto()
    RIGHT = auto()


@dataclasses.dataclass
class Intersection:
    """
    intersection class is used to represent an intersection
    """
    name: str
    coordinates: List[Tuple[int, int]]  # in meters
    in_coord: List[int]
    out_coord: List[int]
    directions_degree: List[int]
    center: Optional[Tuple[float, float]] = None
    isolated: bool = False
    start: Optional[List[Tuple[int, int]]] = None
    goal: Optional[List[Tuple[int, int]]] = None
    memo: Optional[str] = None

    def __post_init__(self):
        # convert coordinates from cm to m
        self.coordinates = [(x / 100, y / 100) for x, y in self.coordinates]
        self.in_coord = [(x / 100, y / 100) for x, y in self.in_coord]
        self.out_coord = [(x / 100, y / 100) for x, y in self.out_coord]
        self.shape = Polygon(*self.coordinates)
        self.center = np.mean(np.array(self.coordinates), axis=0).tolist()


def normalize_angle(angle: float) -> float:
    """
    Normalize the angle to the range of [0, 360)
    """
    while angle < 0:
        angle += 360
    while angle >= 360:
        angle -= 360
    return angle


class Vector2D:
    '''
    2D vector thar represents direction in 2D space.
    It is used to represent the shape of the intersection and the location of the intersection.
    It is also used to represent the location and direction of the robot.
    '''
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def __str__(self) -> str:
        return f"({self.x}, {self.y})"

    def __repr__(self) -> str:
        return f"Vector2D(x={self.x}, y={self.y})"

    def __add__(self, other):
        return Vector2D(self.x + other.x, self.y + other.y)

    def __sub__(self, other):
        return Vector2D(self.x - other.x, self.y - other.y)

    def magnitude(self):
        return math.sqrt(self.x**2 + self.y**2)

    def dot(self, other):
        return self.x * other.x + self.y * other.y

    def determinant(self, other):
        return self.x * other.y - self.y * other.x

    def angle_with(self, other):
        '''
        Get the cosine of the angle between the two vectors
        if the other vector is right, the angle is positive
        if the other vector is left, the angle is negative
        '''
        cosine_angle = self.dot(other) / (self.magnitude() * other.magnitude())

        # Get the angle in radians
        angle = math.acos(cosine_angle)
        angle = math.degrees(angle)

        # Use the determinant to decide the sign of the angle
        if self.determinant(other) < 0:
            angle = -angle

        return angle


@dataclasses.dataclass
class TurningPointDetectionResult:
    directions: [Vector2D]
    location: Vector2D
    is_intersection: bool
    intersection_id: str = ""
    is_valid_intersection: bool = True

    def __bool__(self):
        return self.is_valid_intersection

    def __post_init__(self):
        # determine the type of the intersection
        if (len(self.directions) == 2 and self.directions[0].angle_with(self.directions[1]) > 160) or len(self.directions) == 1:
            self.is_intersection = False
        else:
            self.is_intersection = True

    def find_specified_direction(self, robot_direction: Vector2D, spcified_direction: Direction) -> Optional[Vector2D]:
        '''
        find the specified direction in the intersection relative to the robot direction

        Parameters
        ----------
        robot_direction: the direction of the robot
        direction: the specified direction relative to the robot direction

        Examples
        --------
        # Turn right in the first intersection
        >>> def execute_command():
        >>>     intersection = None
        >>>     while not intersection:
        >>>         robot_control.move_forward(SMALL_DISTANCE)
        >>>         intersection = robot_control.detect_turning_point()
        >>>         if not is_valid_intersection(intersection): continue
        >>>         direction_to_turn = intersection.find_specified_direction(robot_control.direction, Direction.RIGHT)
        >>>         if direction_to_turn:
        >>>             robot_control.turn(direction_to_turn)
        >>>             break
        '''
        if not self.is_intersection:
            print("not intersection")
            return None

        print(f"find_specified_direction | robot_direction: {robot_direction}, specified_direction: {spcified_direction}")
        direction_to_turn = None
        for direction in self.directions:
            angle = direction.angle_with(robot_direction)
            print(f"  angle: {angle} = {direction} angle_with {robot_direction}")
            print(f"  find_specified_direction | turning point angle: {angle} (direction: {direction}, robot_direction: {robot_direction}, specified_direction: {spcified_direction})")
            if spcified_direction == Direction.FORWARD and abs(angle) <= INTERSECTION_THRESH:
                direction_to_turn = direction
                print(f"  find_specified_direction | turning direction: Direction.FORWARD")
                break
            elif spcified_direction == Direction.BACK and abs(angle) >= 180 - INTERSECTION_THRESH:
                direction_to_turn = direction
                print(f"  find_specified_direction | turning direction: Direction.BACK")
                break
            elif spcified_direction == Direction.RIGHT and angle < 0 and abs(angle) > INTERSECTION_THRESH:
                direction_to_turn = direction
                print(f"  find_specified_direction | turning direction: Direction.RIGHT")
                break
            elif spcified_direction == Direction.LEFT and angle > 0 and abs(angle) > INTERSECTION_THRESH:
                direction_to_turn = direction
                print(f"  find_specified_direction | turning direction: Direction.LEFT")
                break
        return direction_to_turn

    def contains_specified_directions(self, robot_direction: Vector2D, spcified_directions: List[Direction]) -> bool:
        '''
        confirm if turning_point contains specified direction relative to robot_direction.
        return true if turning_point contains all specified direction relative to robot_direction, otherwise return false

        Parameters
        ----------
        robot_direction: the direction of the robot
        directions: the direction which we want to confirm if the turning_point leads to to. e.g. [Direction.RIGHT, Direction.LEFT] if we want to confirm the turning_point is T-junction

        Examples
        --------
        # Confirm if the detected turning_point is T-junction.
        >>> def execute_command():
        >>>     while True:
        >>>         robot_control.move_forward(SMALL_DISTANCE)
        >>>         turning_point = robot_control.detect_turning_point()
        >>>         if turning_point.contains_specified_directions(turning_point, robot_control.direction, [Direction.LEFT, Direction.RIGHT]) and not turning_point.contains_specified_directions(turning_point, robot_control.direction, [Direction.FORWARD]):
        >>>             print('T-junction found')
        >>>             break
        '''
        # self.is_valid_intersection = False  # reset is_valid_intersection
        for direction in spcified_directions:
            print(f"specified direction: {direction}")
            # if not self.find_specified_direction(robot_direction, direction):
            #     print(f"  specified direction not found: {direction}")
            #     return False
            if self.find_specified_direction(robot_direction, direction):
                print(f"  specified direction found: {direction}")
                return True
        # print(f"  all specified directions found ({spcified_directions})")
        # return True
        print(f"  all specified directions not found ({spcified_directions})")
        return False


@dataclasses.dataclass
class ObjectDetectionResult:
    '''
    store the result of object detection

    Parameters
    ----------
    object_name: the name of the object detected
    bounding_box: the bounding box of the object detected stored in the format of [x_min, y_min, x_max, y_max] format. The coordinate is in the coordinate system of the image. The origin is at the top left corner of the image. The x axis is pointing to the right and the y axis is pointing down. Each value is between 0 to 1. 0 represents the left/top of the image and 1 represents the right/bottom of the image.
    tracking_id: the tracking id of the object detected
    x1: raw x coordinate of the top-left corner of the bounding box
    y1: raw y coordinate of the top-left corner of the bounding box
    x2: raw x coordinate of the bottom-right corner of the bounding box
    y2: raw y coordinate of the bottom-right corner of the bounding box
    '''
    object_name: str
    bounding_box: List[float]  # [x_min, y_min, x_max, y_max]
    tracking_id: str
    x1: float
    y1: float
    x2: float
    y2: float


@dataclasses.dataclass
class RobotState:
    vehicle: carla.Vehicle
    reverse_y: bool = False
    flip_y: bool = False

    @property
    def location(self):
        location = self.vehicle.get_location()
        location_vector = Vector2D(location.x, location.y)
        return location_vector

    @property
    def direction(self):
        direction = self.vehicle.get_transform().rotation.yaw
        # set -y axis as the front direction (i.e., 0 degree)
        print(f"direction angle: {direction}")
        if self.reverse_y:
            direction += 90
        # else:
        #     direction += 90
        if not self.flip_y:
            direction_vector = Vector2D(math.sin(math.radians(direction)), math.cos(math.radians(direction)))  # note: the y axis is flipped
        else:
            direction_vector = Vector2D(math.cos(math.radians(direction)), math.sin(math.radians(direction)))
        print(f"angle: {direction}, vector: {direction_vector}")

        return direction_vector

    def __str__(self) -> str:
        return f"location: {self.location}, direction: {self.direction}"

    def __repr__(self) -> str:
        return f"RobotState(location={self.location}, direction={self.direction})"


@dataclasses.dataclass
class Segment:
    """
    segment class is used to represent a segment of a road
    The robot is expected to run the center path of the segment
    """
    name: str
    coordinates: List[Tuple[int, int]]  # in meters
    in_coord: Optional[List[Tuple[int, int]]] = None
    out_coord: Optional[List[Tuple[int, int]]] = None
    directions_degree: Optional[List[int]] = None
    is_intersection: bool = False
    path_points: Optional[List[Tuple[float, float]]] = None
    center: Optional[Tuple[float, float]] = None
    should_reverse_y: bool = False
    should_flip_y: bool = False
    world_debug: Optional[Any] = None
    draw_color: bool = False

    directions_vectors: Optional[List[Vector2D]] = dataclasses.field(default_factory=list)
    detected_locations: List[Tuple[float, float]] = dataclasses.field(default_factory=list)

    def get_detection_result(self) -> TurningPointDetectionResult:
        directions: List[Vector2D] = []
        location = np.mean(np.asarray(self.coordinates), axis=0)

        for direction_degree in self.directions_degree:
            # direction_vector = Vector2D(math.sin(math.radians(direction_degree)), -math.cos(math.radians(direction_degree)))
            direction_vector = self.calc_vector_from_angle(direction_degree)
            # if self.should_reverse_y:
            #     direction_vector = Vector2D(direction_vector.x, -direction_vector.y)
            # if self.should_flip_y:
            #     direction_vector = Vector2D(direction_vector.x, -direction_vector.y)
            print(f"direction_degree: {direction_degree} -> direciton_vector: {direction_vector}")
            directions.append(direction_vector)
        
        detected_results = TurningPointDetectionResult(
            directions=directions,
            location=Vector2D(location[0], location[1]),
            is_intersection=self.is_intersection,
            intersection_id=self.name
        )
        return detected_results

    def calc_vector_from_angle(self, angle: float) -> Vector2D:
        """
        calculate the vector from the angle
        Args:
            angle (float): the angle in degree

        Returns:
            Vector2D: the vector
        """
        if self.should_flip_y:
            return Vector2D(math.cos(math.radians(angle)), math.sin(math.radians(angle)))
        else:
            return Vector2D(math.sin(math.radians(angle)), -math.cos(math.radians(angle)))

    
    def calc_path_points(self, start: np.ndarray, end: np.ndarray) -> List[Tuple[float, float]]:
        """
        calculate path points, 0.1m interval between each point, along the center path of the segment
        Args:
            start (np.ndarray): the start point of the path
            end (np.ndarray): the end point of the path

        Returns:
            List[Tuple[float, float]]: the path points
        """
        # calculate the unit vector of the segment
        unit_vector = end - start
        unit_vector = unit_vector / np.linalg.norm(unit_vector)
        # calculate the number of points
        num_points = int(np.linalg.norm(end - start) / 0.1)
        path_points = []
        for i in range(num_points):
            point = start + unit_vector * i * 0.1
            path_points.append((point[0], point[1]))
        return path_points

    def __post_init__(self):
        self.shape = Polygon(*self.coordinates)
        # calculate path points, 0.1m interval between each point, along the center path of the segment
        # if is_intersection, path are divided to 2 parts, from center of in_coord to center of coordinates, and from center of coordinates to center of out_coord
        # else, path consists of only one part, from center of in_coord to center of out_coord
        self.path_points = []

        if self.in_coord is not None and self.out_coord is not None:
            center_in_coord = np.mean(np.array(self.in_coord), axis=0)
            center_out_coord = np.mean(np.array(self.out_coord), axis=0)
            self.center = np.mean(np.array(self.coordinates), axis=0)

            if self.is_intersection:
                self.path_points += self.calc_path_points(center_in_coord, self.center)
                self.path_points += self.calc_path_points(self.center, center_out_coord)
            else:
                self.path_points += self.calc_path_points(center_in_coord, center_out_coord)
            # calc "correct" turn direction
            # correct turn direction is calculated as the angle between 
            # center -> center_out_coord
            out_vector = Vector2D(center_out_coord[0], center_out_coord[1])
            center_vector = Vector2D(self.center[0], self.center[1])
            center_to_out_vector = out_vector - center_vector
            self.correct_turn_direction = center_to_out_vector.angle_with(Vector2D(0, 1))
            if self.correct_turn_direction < 0:
                self.correct_turn_direction += 360
            elif self.correct_turn_direction > 360:
                self.correct_turn_direction -= 360
            
            if 0 <= self.correct_turn_direction < 45 or 315 <= self.correct_turn_direction <= 360:
                self.correct_turn_direction = 0
            elif 45 <= self.correct_turn_direction < 135:
                self.correct_turn_direction = 90
            elif 135 <= self.correct_turn_direction < 225:
                self.correct_turn_direction = 180
            elif 225 <= self.correct_turn_direction < 315:
                self.correct_turn_direction = 270
            else:
                raise ValueError(f"incorrect correct_turn_direction; {self.correct_turn_direction}")
        
        # draw four points of the segment
        if self.draw_color:
            for point in self.coordinates:
                self.world_debug.draw_point(
                    carla.Location(point[0], point[1], 0.4), 
                    size=0.2, color=carla.Color(r=0, g=255, b=0), 
                    life_time=0, persistent_lines=True
                )
        # draw direction arrow of the segment
        # directions are represented as: directions_degree: [0, 90, 180]
        if self.directions_degree is not None:
            for direction_degree in self.directions_degree:
                # calc direction vector
                direction_vector = self.calc_vector_from_angle(direction_degree)
                print(f"{self.name} | direction_degree: {direction_degree} -> direciton_vector: {direction_vector}")

                arrow_begin_point = [self.center[0], self.center[1]]
                arrow_end_point = [self.center[0] - 0.5 * math.sin(math.radians(direction_degree)), self.center[1] + 0.5 * math.cos(math.radians(direction_degree))]
                if self.should_reverse_y:
                    arrow_end_point = [self.center[0] - 0.5 * math.sin(math.radians(direction_degree)), self.center[1] - 0.5 * math.cos(math.radians(direction_degree))]
                if self.should_flip_y:
                    arrow_end_point = [self.center[0] + 0.5 * math.cos(math.radians(direction_degree)), self.center[1] + 0.5 * math.sin(math.radians(direction_degree))]
                if self.draw_color:
                    self.world_debug.draw_arrow(
                        carla.Location(arrow_begin_point[0], arrow_begin_point[1], 0.8), 
                        carla.Location(arrow_end_point[0], arrow_end_point[1], 0.8), 
                        thickness=0.03, arrow_size=0.05, color=carla.Color(r=0, g=0, b=255), 
                        life_time=0, persistent_lines=True
                    )

    def calc_distance_from_point(self, point: Tuple[float, float]) -> float:
        """
        calculate the distance from the point to the segment (i.e., the line between the in_coord and the out_coord)
        Note: the distance is with sign, so the distance is negative if the point is on the left side of the segment, and positive if the point is on the right side of the segment
        Args:
            point (Tuple[float, float]): the point to calculate the distance from

        Returns:
            float: the distance from the point to the segment
        """
        point = np.array(point)

        # convert coordinates to numpy array
        center_in_coord = np.mean(np.array(self.in_coord), axis=0)
        center_out_coord = np.mean(np.array(self.out_coord), axis=0)

        if self.is_intersection:
            dist_to_in_coord = np.linalg.norm(center_in_coord - point)
            dist_to_out_coord = np.linalg.norm(center_out_coord - point)
            if dist_to_in_coord < dist_to_out_coord:
                in_coord = center_in_coord
                out_coord = self.center
            else:
                in_coord = self.center
                out_coord = center_out_coord
        else:
            in_coord = center_in_coord
            out_coord = center_out_coord

        # calculate the distance from the point to the line segment (i.e., the line between the in_coord and the out_coord)
        if self.draw_color:
            self.world_debug.draw_point(carla.Location(in_coord[0], in_coord[1], 0.4), size=0.2, color=carla.Color(r=255, g=0, b=0), life_time=0, persistent_lines=True)
            self.world_debug.draw_point(carla.Location(out_coord[0], out_coord[1], 0.4), size=0.2, color=carla.Color(r=255, g=0, b=0), life_time=0, persistent_lines=True)
        dist = np.cross(out_coord - in_coord, in_coord - point) / np.linalg.norm(out_coord - in_coord)
        return dist


def sort_clockwise(coordinates: List[Tuple[int, int]]) -> List[Tuple[int, int]]: 
    # sort the coordinates; start from top left, clockwise
    # 1. first, calculate the center of the coordinates
    center_x = sum([x for x, y in coordinates]) / len(coordinates)
    center_y = sum([y for x, y in coordinates]) / len(coordinates)

    # 2. calculate the angle of each coordinate with the center
    angles = []
    for x, y in coordinates:
        angle = math.atan2(y - center_y, x - center_x)
        # convert angle from (-pi, pi) to (-pi/2, 3pi/2)
        if angle < -math.pi / 2:
            angle += 2 * math.pi
        angles.append(angle)

    # 3. sort the coordinates by the angle
    sorted_coordinates = [coord for _, coord in sorted(zip(angles, coordinates))]

    return sorted_coordinates


class RobotControl:
    def __init__(
            self,
            world,
            vehicle: Optional[carla.Vehicle] = None,
            intersections: Optional[List[Intersection]] = None,
            use_lidar: bool = False,
            use_camera: bool = False,
            example_id: int = -1,
            draw_color: bool = False,
            debug: bool = False,
            log_level: str = "debug",
            timeout: int = 15,  # minutes,
            route_idx: Optional[int] = None,
            no_save: bool = False,
            use_wide_camera: bool = False,
            should_reverse_y: bool = False,
            should_flip_y: bool = False,
            rgb_output_dir: Optional[str] = None,
            max_throttle: float = 0.5
        ):
        """Base class for robot control

        Args:
            world (_type_): _description_
            vehicle (Optional[carla.Vehicle], optional): _description_. Defaults to None.
            intersections (Optional[List[Intersection]], optional): _description_. Defaults to None.
            use_lidar (bool, optional): _description_. Defaults to False.
            use_camera (bool, optional): _description_. Defaults to False.
            example_id (int, optional): _description_. Defaults to -1.
            draw_color (bool, optional): _description_. Defaults to False.
            debug (bool, optional): _description_. Defaults to False.
            log_level (str, optional): _description_. Defaults to "debug". options: "info", "error", "trace"
            timeout (int, optional): _description_. Defaults to 35.
            route_idx (Optional[int], optional): _description_. Defaults to None.
            no_save (bool, optional): _description_. Defaults to False.
            use_wide_camera (bool, optional): _description_. Defaults to False.
        """
        self.example_id = example_id
        if rgb_output_dir is not None:
            self.rgb_output_dir = rgb_output_dir
        else:
            raise ValueError("rgb_output_dir is not set")
        self.no_save = no_save
        self.use_wide_camera = use_wide_camera

        self.should_reverse_y = should_reverse_y
        self.should_flip_y = should_flip_y

        self.timeout = timeout

        logger.remove()
        # add log output file
        if not self.no_save:
            logger.add(f"{self.rgb_output_dir}/output_{example_id}.log", level=log_level.upper())
        logger.add(sys.stderr, colorize=True, format=f"({example_id}) " + "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | {level} | <level>{message}</level>" , level=log_level.upper())

        if not self.no_save:
            logger.debug(f"rgb output directory: {os.path.abspath(self.rgb_output_dir)}")
        else:
            logger.debug("no_save option is set to True; no output will be saved")

        self.vehicle = vehicle
        self.max_throttle = max_throttle
        self.min_throttle = 0.1
        self.margin = 0.05
        self.angle_margin = 1.0

        self.is_in_correct_path = True

        self.world = world
        self.spectator = self.world.get_spectator()
        self.world_debug = self.world.debug
        self.draw_color = draw_color

        self.use_lidar = use_lidar
        self.use_camera = use_camera

        self.debug = debug

        self.intersections = intersections

        # save intersections which has already visited
        self.visited_intersections: List[Intersection] = []

        # detected objects
        self.detected_object_ids: Set[str] = []

        # create segments
        self.segments: List[Segment] = []
        for i, intersection in enumerate(self.intersections):
            # 1. add intersection as a segment
            # if directions_degree only contains 0 and 180, then the intersection is actually a straight road
            if len(set(intersection.directions_degree)) == 2 and 0 in intersection.directions_degree and 180 in intersection.directions_degree:
                is_intersection = False
            else:
                is_intersection = True
            self.segments.append(Segment(
                name=f"intersection_{intersection.name}",
                coordinates=sort_clockwise(intersection.coordinates),
                in_coord=intersection.in_coord,
                out_coord=intersection.out_coord,
                directions_degree=intersection.directions_degree,
                is_intersection=is_intersection,
                should_reverse_y=should_reverse_y,
                should_flip_y=should_flip_y,
                world_debug=self.world_debug,
                draw_color=self.draw_color
            ))
            # 2. add the road between the current intersection and the next intersection as a segment
            if i == len(self.intersections) - 1 or self.intersections[i + 1].isolated:
                # if the current intersection is the last intersection, then skip
                continue
            else:
                next_intersection = self.intersections[i + 1]
                coordinates = [] + intersection.out_coord + next_intersection.in_coord
                # sort the coordinates; start from top left, clockwise
                coordinates = sort_clockwise(coordinates)

                self.segments.append(Segment(
                    name=f"segment_{intersection.name}_{next_intersection.name}",
                    coordinates=coordinates,
                    in_coord=intersection.out_coord,
                    out_coord=next_intersection.in_coord,
                    should_reverse_y=should_reverse_y,
                    should_flip_y=should_flip_y,
                    world_debug=self.world_debug,
                    draw_color=self.draw_color
                ))

        # for debug, draw center path of the segments
        if self.draw_color:
            segment_to_color = {}
            # define colors (0 or 1 for each RGB channel; 8 colors in total)
            colors = list(itertools.product([0, 1], repeat=3))
            for i, segment in enumerate(self.segments):
                for point in segment.path_points:
                    if segment.name not in segment_to_color:
                        segment_to_color[segment.name] = colors[i % len(colors)]
                    color = segment_to_color[segment.name]
                    self.world_debug.draw_point(carla.Location(point[0], point[1], 0.3), size=0.1, color=carla.Color(r=int(color[0]), g=int(color[1]), b=int(color[2])), life_time=0, persistent_lines=True)


    @property
    def robot_state(self) -> RobotState:
        return RobotState(vehicle=self.vehicle, reverse_y=self.should_reverse_y, flip_y=self.should_flip_y)

    @property
    def location(self) -> Vector2D:
        return self.robot_state.location

    @property
    def direction(self) -> Vector2D:
        return self.robot_state.direction

    def debug_print(self, text: str):
        if not self.debug:
            return
        if self.world is None:
            return

        vehicle_location = self.vehicle.get_location()
        if self.draw_color:
            self.world_debug.draw_string(
                carla.Location(vehicle_location.x, vehicle_location.y, vehicle_location.z + 1), 
                text, draw_shadow=True, 
                color=carla.Color(r=255, g=0, b=0), life_time=0.2, 
                persistent_lines=True
            )

    def move_forward(self, distance: float, force: bool = False, should_turn: bool = False):
        """
        Commands the robot to move forward by the specified distance.

        Parameters
        ----------
        distance : float
            The distance to move forward, in meters.
        Examples
        --------
        # Commands the robot to move forward by 2.5 meter.
        >>> move_forward(ego_vehicle, distance=2.5)
        """
        def _intersection_has_turn(_intersection: Intersection) -> bool:
            """
            check if the intersection has a turn path
            """
            if _intersection is None:
                return False
            # if _intersection.directions_degree is not None and len(_intersection.directions_degree) < 3:  # detect turn by checking directions_degree; detect only junction which has more than 2 directions
            #     return False
            if len({tuple(c) for c in _intersection.in_coord} & {tuple(c) for c in _intersection.out_coord}) > 0:  # detect turn by checking in_coord and out_coord; detect all turn
                return True
            else:
                return False

        logger.debug(f"move forward {distance} meters (location: {self.location}, direction: {self.direction})")

        # WIP MODIFICATION: even if the robot is in the intersection, it can move forward
        
        # if the robot is in the intersection and cannot move forward, then raise an error
        # if not force:
        #     intersection = self.detect_turning_point()
        #     if is_intersection_shape_correct(intersection, self.direction, [], [Direction.FORWARD], [Direction.BACK, Direction.LEFT, Direction.RIGHT]):
        #         self.stop()
        #         raise ValueError("the robot is in the intersection and cannot move forward")

        is_reverse = False if distance > 0.0 else True
        distance = abs(distance)

        # use PID to control the steering to follow the center path of the segment
        pid = PID(-0.7, 0, -0.3, setpoint=0)
        pid.output_limits = (-0.4, 0.4)

        initial_location = self.vehicle.get_location()

        moving_start_time = time.time()
        velocities = []

        while True:
            # find the segment the robot is in
            segment = self.detectSegment()
            if segment is not None:
                self.debug_print(f"{segment.name} (forward)")
            else:
                self.debug_print("no segment (forward)")

            if self.is_collided:
                logger.debug("collided")
                self.stop()
                raise ValueError("Collision detected during move forward")
                break

            vehicle_location = self.vehicle.get_location()
            current_distance = abs(vehicle_location.distance(initial_location))

            error = distance - current_distance
            if error <= self.margin:
                error_to_center = error
                break

            if error > 0.5:
                throttle = self.max_throttle
            else:
                throttle = max(min((1 / distance) * error, self.max_throttle), 0.0)

            # control steering
            if segment is None:
                steer = 0.0
                error_to_center = 0.0
            elif not should_turn and _intersection_has_turn(segment):
                # if the robot is in the intersection and try to move forward,
                # disable path following algorithm and just move forward
                # if forward path is the correct path, then follow the path
                # else, disable path following algorithm and just move forward

                # check the intersection has a forward path by checking in_coord and out_coord
                # if in_coord and out_coord share the same x or y coordinate, then the intersection has a turn path
                steer = 0.0
                error_to_center = 0.0
            else:
                tip_location = self.get_tip_xy_position()
                error_to_center = segment.calc_distance_from_point(tip_location)
                steer = pid(error_to_center)
            # print(f"error to center: {error_to_center:.3f}, steer: {steer:.3f}")

            if not self.is_in_correct_path:
                steer = 0.0  # if the robot is not in the correct path, then disable path following algorithm and just move forward
            self.vehicle.apply_control(carla.VehicleControl(
                throttle=throttle + self.min_throttle,
                steer=steer,
                reverse=is_reverse
            ))
            self.set_spectator()
            # if self.use_lidar:
            #     raise NotImplementedError("lidar is not implemented")
            #     self.lidar.update_window()
            time.sleep(0.1)

            # if the robot is not moving for 30 seconds, then stop
            current_velocity_vector = self.vehicle.get_velocity()
            current_velocity = np.linalg.norm([current_velocity_vector.x, current_velocity_vector.y])

            velocities.append({"velocity": current_velocity, "time": time.time()})

            # get average velocity for the last 30 seconds
            latest_velocities = [v["velocity"] for v in velocities if v["time"] > time.time() - 30]
            average_velocity = sum(latest_velocities) / len(latest_velocities) if len(latest_velocities) > 0 else 1000

            # if the robot is not moving for 30 seconds, then stop
            if average_velocity < 0.1 and time.time() - moving_start_time > 30:
                self.stop()
                raise ValueError("the robot is not moving for 30 seconds; maybe stuck with obstacles")

        self.stop()
        logger.debug(f"final error = {error_to_center:.3f}")

    def turn(self, direction: Union[Vector2D, float, int]):
        '''
        Commands the robot to turn by the specified angle.
        
        Parameters
        ----------
        direction :
            The direction to turn. Can be Vector2D or float.
            if the value is provided in Vector2D, The robot will turn from the current orientation to the specified vector.
            if the value is provided in float (the unit is degrees), the robot will turn from the current orientation to the specified amount.

        Examples
        --------
        # Turn right in a intersection, when is direction is Vector2D
        >>> def execute_command():
        >>>     turning_point = robot_control.detect_turning_point()    
        >>>     direction_to_turn = turning_point.find_specified_direction(robot_control.direction, Direction.RIGHT)
        >>>     if direction_to_turn and turning_point.contains_specified_directions(robot_control.direction, [Direction.RIGHT]):
        >>>         robot_control.turn(direction_to_turn)

        # Turn right in a intersection, when is direction is float
        >>> def execute_command():
        >>>     turning_point = robot_control.detect_turning_point()
        >>>     direction_to_turn = turning_point.find_specified_direction(robot_control.direction, Direction.RIGHT)
        >>>     if direction_to_turn and turning_point.contains_specified_directions(robot_control.direction, [Direction.RIGHT]):
        >>>         angle_to_turn = direction_to_turn.angle_with(robot_control.direction) # angle_to_turn is float
        >>>         robot_control.turn(angle_to_turn)
        '''
        # if isinstance(direction, Direction):
        #     if direction == Direction.FORWARD:
        #         raise ValueError("direction must be either LEFT, RIGHT, or BACK; FORWARD is not allowed")
        #     elif direction == Direction.BACK:
        #         raise ValueError("direction must be either LEFT, RIGHT, or FORWARD; BACK is not allowed")
        #     elif direction == Direction.LEFT:
        #         turn_angle = -90
        #     elif direction == Direction.RIGHT:
        #         turn_angle = 90
        #     else:
        #         raise ValueError(f"UNKNOWN direction; {direction}")
        if isinstance(direction, float) or isinstance(direction, int):
            turn_angle = direction
        elif isinstance(direction, Vector2D):
            logger.debug(f"turn {direction}")
            turn_angle = direction.angle_with(self.robot_state.direction)
            if self.should_reverse_y:
                turn_angle = -turn_angle
            if self.should_flip_y:
                turn_angle = -turn_angle  # TODO: NEED CHECK
                print(f"turn_angle: {turn_angle}")
        elif direction is None:
            raise ValueError("no available direction to turn")
        else:
            raise ValueError(f"UNKNOWN direction type; {type(direction)}")
        logger.debug(f" ({turn_angle:.3f} degrees)")
        self.turn_by_angle(turn_angle)


    def turn_by_angle(self, angle: float):
        '''
        Commands the robot to turn by the specified angle.
                Try not using this function like
                turn(angle: 90)
                as the right or left in the description does not always exact right or left

        Parameters
        ----------
        angle : float
            in degrees. Positive is clockwise. Negative is counter-clockwise.
            right turn is positive, left turn is negative

        Examples
        --------
        # Turn left in the next intersection
        >>> def execute_command():
        >>>     intersections = RobotControl.detect_turning_point()
        >>>     for intersection in intersections:
        >>>         for direction in intersection.shape:
        >>>             angle = direction.angle_with(robot_state.direction)
        >>>             if angle < 0 and abs(angle) > INTERSECTION_THRESH:  # This means there's a left direction. As the angle with front direction is negative, we use threshilding of INTERSECTION_THRESH degrees to avoid detecting the front direction as a left direction.
        >>>                 RobotControl.turn(angle)  # Turn left
        >>>                 break
        '''
        logger.debug(f"turn {angle:.3f} degrees")
        # angle must be in range (-180, 180)
        if angle > 180 or angle < -180:
            self.stop()
            raise ValueError("angle must be in range (-180, 180)")

        initial_rotation = self.vehicle.get_transform().rotation
        initial_yaw = initial_rotation.yaw

        segment = self.detectSegment()
        if segment is None:
            self.stop()
            raise ValueError("try to turn in a non-intersection area")
        if not segment.is_intersection:
            self.stop()
            raise ValueError("trying to turn in a non-intersection area")

        while True:
            # move towards the center of the intersection
            segment = self.detectSegment()
            if segment is None:
                self.stop()
                raise ValueError("try to turn in a non-intersection area")
            segment_center = np.mean(np.array(segment.coordinates), axis=0)
            print(f"segment center: {segment_center}")
            vector_to_center = Vector2D(segment_center[0], segment_center[1]) - self.robot_state.location
            robot_direction_vector = self.robot_state.direction
            angle_to_center = vector_to_center.angle_with(robot_direction_vector)

            # if robot is in 0.5m behind the center, stop
            if abs(angle_to_center) <= 90 and vector_to_center.magnitude() <= 0.6:
                break
            print(f"angle to center: {angle_to_center}, distance to center: {vector_to_center.magnitude()}")
            self.move_forward(0.25, force=True, should_turn=True)

        while True:
            # check if the robot is in the intersection
            segment: Segment = self.detectSegment()
            if segment is not None:
                self.debug_print(f"segment {segment.name} (turn)")
            vehicle_rotation = self.vehicle.get_transform().rotation
            # note: the rotation is in degrees (-180, 180)
            # so we need to add special case for the angle is around 180
            current_yaw = vehicle_rotation.yaw
            current_angle = current_yaw - initial_yaw
            raw_error = angle - current_angle
            # define error in range (-180, 180)
            if raw_error < -180:
                error = raw_error + 360
            elif raw_error > 180:
                error = raw_error - 360
            else:
                error = raw_error
            # print(f"current angle: {current_angle}, error: {error}, raw_error: {raw_error}")
            if abs(error) <= self.angle_margin:
                logger.debug("reached the target rotation")
                break

            if error > 0:
                steer = 0.5
            else:
                steer = -0.5

            self.set_spectator()
            # if self.use_lidar:
            #     raise NotImplementedError("lidar is not implemented")
            #     self.lidar.update_window()
            if self.use_lidar:
                throttle = 0.25
            else:
                # throttle = 0.15
                throttle = 0.25
            
            self.vehicle.apply_control(carla.VehicleControl(
                throttle=throttle, steer=steer, reverse=False
            ))
            time.sleep(0.1)
        self.stop()
        # time.sleep(0.01)
        self.visited_intersections.append(segment)
        logger.debug(f" final error = {error:.3f}")

        # check if the robot is turned to the correct direction
        if segment is not None:
            correct_direction_vector = Vector2D(math.sin(math.radians(segment.correct_turn_direction)), math.cos(math.radians(segment.correct_turn_direction)))
            logger.debug(f"correct direction vector: {correct_direction_vector}; current direction vector: {self.robot_state.direction}")
            logger.debug(f"angle between correct direction and current direction: {self.robot_state.direction.angle_with(correct_direction_vector)}")
            if self.robot_state.direction.angle_with(correct_direction_vector) > 45 or self.robot_state.direction.angle_with(correct_direction_vector) < -45:
                logger.debug(f"incorrect direction; correct direction is {segment.correct_turn_direction}, current direction is {self.robot_state.direction.angle_with(Vector2D(0, 1))}")
                logger.debug("turn self.is_in_correct_path to False")
                self.is_in_correct_path = False

        print_position(self.vehicle)
        print_rotation(self.vehicle)

    def stop(self):
        self.vehicle.apply_control(carla.VehicleControl(
            throttle=0.0, brake=1.0, steer=0.0, reverse=False
        ))
        time.sleep(0.01)

    def get_xy_position(self) -> Tuple[float, float]:
        location = self.vehicle.get_location()
        return location.x, location.y

    def get_tip_xy_position(self) -> Tuple[float, float]:
        # distance from the center to the tip (i.e., head of the robot) is 0.2m
        center_location = self.vehicle.get_location()
        yaw = self.vehicle.get_transform().rotation.yaw
        yaw_rad = math.radians(yaw)
        tip_x = center_location.x + 0.2 * math.cos(yaw_rad)
        tip_y = center_location.y + 0.2 * math.sin(yaw_rad)
        return tip_x, tip_y

    def initialize(self, location=(4.6, -1.4), rotation=270, z=-1.6):
        if self.vehicle is not None:
            logger.debug("destroying the previous vehicle")
            self.vehicle.destroy()
            self.vehicle = None

        # set the robot to the initial position
        logger.debug("set up vehicle")
        initial_z = z
        ego_bp = self.world.get_blueprint_library().find('vehicle.suitcase.suitcase')
        spawn_point = carla.Transform(carla.Location(location[0], location[1], initial_z), carla.Rotation(0, rotation, 0))

        logger.debug("spawning vehicle")
        ego_vehicle = self.world.spawn_actor(ego_bp, spawn_point)
        self.vehicle = ego_vehicle

        # wait for the vehicle to be ready
        time.sleep(1)
        logger.debug("vehicle spawned")

        # set the spectator position
        logger.debug("set spectator")
        self.spectator = self.world.get_spectator()
        self.set_spectator()
        logger.debug("spectator setup done")

        # set up obstacle sensor
        # first, destroy all the other obstacle sensor
        sensors = [sensor for sensor in self.world.get_actors() if sensor.type_id.startswith('sensor.other.obstacle')]
        for sensor in sensors:
            # print(f"destroying sensor {sensor}")
            sensor.destroy()

        blueprint_library = self.world.get_blueprint_library()
        collision_sensor_bp = blueprint_library.find('sensor.other.obstacle')
        collision_sensor_bp.set_attribute('debug_linetrace', 'true')
        collision_sensor_bp.set_attribute('distance', '0.4w')
        collision_sensor_bp.set_attribute('hit_radius', '0.1')
        self.collision_sensor = self.world.spawn_actor(collision_sensor_bp, carla.Transform(carla.Location(0, 0, 0.5)), attach_to=self.vehicle, attachment_type=carla.AttachmentType.Rigid)
        self.collision_history = []
        self.is_collided = False
        self.collision_sensor.listen(lambda event: self.function_handler(event))

        # set up rgb camera sensor
        if self.use_camera:
            self.camera = RGBCamera(
                world=self.world, 
                vehicle=self.vehicle, 
                output_dir=self.rgb_output_dir,
                example_id=self.example_id,
                timeout=self.timeout,
                use_spectator_camera=True,
                no_save=self.no_save,
                wide=self.use_wide_camera
            )
            self.depth_camera = DepthCamera(
                world=self.world,
                vehicle=self.vehicle,
                output_dir=self.rgb_output_dir,
                log_location=False,
                no_save=self.no_save,
                wide=self.use_wide_camera
            )
            self.camera.toggle_sensor()
            self.depth_camera.toggle_sensor()

            self.detector = Detector(
                output_dir=self.rgb_output_dir,
                no_save=self.no_save
            )
            # self.default_labels = ["door", "door plate", "door knob", "chair"]
            self.default_labels = []
            self.convert_label = {
                "room number plate": "door plate",
                "room number": "door plate",
                "door number": "door plate",
                "door number plate": "door plate"
            }
        
        # set up lidar sensor
        # lidar setup
        if self.use_lidar:
            if not self.use_camera:
                raise ValueError("lidar cannot be used without camera")
            # raise NotImplementedError("lidar is not implemented")
            self.lidar = LidarSensor(
                world=self.world, vehicle=self.vehicle, 
                rgb_sensor=self.camera, output_dir=self.rgb_output_dir,
                no_save=self.no_save
            )
            self.lidar.toggle_sensor()

    def function_handler(self, event):
        # record frame number and collision event
        self.collision_history.append((event.frame, 1))

        # if over 50% of recent 20 frames are collision, then set is_collided to True
        if self.is_collided:
            self.collision_sensor.stop()
            return

        if len(self.collision_history) > 20:
            self.collision_history.pop(0)
        if sum([each[1] for each in self.collision_history]) > 10:
            self.is_collided = True
            self.collision_sensor.stop()
            self.stop()
        else:
            self.is_collided = False

    def destroy(self):
        if self.vehicle is not None:
            self.vehicle.destroy()
        self.vehicle = None

    def set_spectator(self):
        # set spectator position relative to the robot
        vehicle_location = self.vehicle.get_location()
        vehicle_rotation = self.vehicle.get_transform().rotation

        # set the spectator position to 2.5m behind and 1m above the robot
        # seeing the robot from the back, same as the robot's direction
        spectator_x = vehicle_location.x - 2.5 * math.cos(math.radians(vehicle_rotation.yaw))
        spectator_y = vehicle_location.y - 2.5 * math.sin(math.radians(vehicle_rotation.yaw))
        spectator_z = vehicle_location.z + 1
        spectator_transform = carla.Transform(carla.Location(spectator_x, spectator_y, spectator_z), carla.Rotation(-10, vehicle_rotation.yaw, vehicle_rotation.roll))
        self.spectator.set_transform(spectator_transform)

    def detect_turning_point(self, current_x: Optional[float] = None, current_y: Optional[float] = None) -> Optional[TurningPointDetectionResult]:
        '''
        detect turning_point from point cloud input from the robot
        returned turning_point is the turning_point the robot is in
        if the robot is not in an turning_point, return None

        TurningPointDetectionResult contains the directions which the robot can proceed
        e.g., if the robot is in a T junction, the returned direction of TurningPointDetectionResult will have three vectors representing left and right
        e.g., if the robot is in a L shaped intersection (dead end which leads to left or right), the returned direction of TurningPointDetectionResult will have one vector representing left or right
        e.g., if the robot is in a intersection that lead to front and right, the returned direction of TurningPointDetectionResult will have two vectors representing front and right
        e.g., if the robot is in a straight corrido (have not reach turning point yet), the returned direction of TurningPointDetectionResult is None
        '''
        # if the robot is in the intersection, return the intersection
        if current_x is None or current_y is None:
            current_x, current_y = self.get_xy_position()

        # check if the robot is in the intersection
        for segment in self.segments:
            if segment.is_intersection and self.isInIntersection(current_x, current_y, segment):
                # do not re-detect the previously visited intersection
                if segment in self.visited_intersections:
                    return None
                
                # do not re-detect the segment which is already detected at near location (0.3m)
                if len(segment.detected_locations) > 0:
                    for detected_location in segment.detected_locations:
                        if np.linalg.norm(np.array([current_x, current_y]) - np.array(detected_location)) < 0.3:
                            logger.debug(f"intersection detected at near location; {detected_location} (current location: {current_x}, {current_y})")
                            return None

                segment.detected_locations.append((current_x, current_y))
                intersections = segment.get_detection_result()
                output_directions = []
                self_direction = self.robot_state.direction
                for inter_direction in intersections.directions:
                    # do not detect the intersection to the backforward direction
                    # TODO: think about it we need to not detect the intersection to the backforward direction, since BACK direction is defined as one of the allowed directions
                    # workaround: remove the BACK direction from the allowed directions in the is_intersection_shape_correct function
                    angle = inter_direction.angle_with(self_direction)
                    print(f"angle: {angle}; self_direction: {self_direction}; inter_direction: {inter_direction}")
                    if abs(angle) <= 180 - INTERSECTION_THRESH:
                        output_directions.append(inter_direction)
                intersections.directions = output_directions
                logger.debug(f"intersection detected: {intersections}")
                self.visited_intersections.append(segment)  # add the intersection to the visited list
                return intersections
        return None

    def detectSegment(self, current_x: Optional[float] = None, current_y: Optional[float] = None):
        if current_x is None or current_y is None:
            current_x, current_y = self.get_xy_position()

        for segment in self.segments:
            if self.isInIntersection(current_x, current_y, segment):
                return segment
        return None

    def isInIntersection(self, x: float, y: float, intersection: Union[Intersection, Segment]) -> bool:
        # check if the robot is in the intersection
        shape = intersection.shape
        point = Point(x, y)
        return shape.encloses_point(point)
    
    def detectRGBImage(self, object_name: str) -> List[ObjectDetectionResult]:
        warnings.warn("detectRGBImage is deprecated. Use detect_from_RGB_image instead")
        return self.detect_from_RGB_image(object_name)

    def detect_from_RGB_image(self, object_name: str) -> List[ObjectDetectionResult]:
        '''
        detect object from RGB image that is specified by the object_name

        Parameters
        ----------
        object_name: the name of the object to be found

        Examples
        --------
        # Find library from RGB image
        >>> def execute_command():
        >>>     return detect_from_RGB_image(object_name: 'library')
        '''
        if not self.use_camera:
            warnings.warn("Camera is not enabled")
            return []

        # load latest image
        object_name = object_name.lower()
        object_name = "-".join(object_name.split())
        object_name = self.convert_label.get(object_name, object_name)
        labels = [object_name] + self.default_labels
        labels = list(set(labels))

        # detect object
        latest_ten_images: List[Image] = [_image.copy() for _image in self.camera.latest_ten_images]
        image_w, image_h = latest_ten_images[0].size

        latest_ten_frames = self.camera.latest_ten_frames.copy()
        latest_ten_depth_images = [_image.copy() for _image in self.depth_camera.latest_ten_images]
        tracked_results = self.detector.multi_frame_track(
            images=latest_ten_images, depth_images=latest_ten_depth_images,
            labels=labels, threshold=0.05, frames=latest_ten_frames
        )
        # flatten tracked_result
        tracked_result_flatten = list(itertools.chain.from_iterable(tracked_results))
        # remove the tracked result if the object is only exist for less than 3 frames
        # group by id
        sorted_tracked_result_by_id = sorted(tracked_result_flatten, key=lambda x: x["id"])
        tracked_result_by_id = more_itertools.groupby_transform(sorted_tracked_result_by_id, lambda x: x["id"])
        tracked_result = []
        for each_id, each_tracked_result in tracked_result_by_id:
            each_tracked_result = list(each_tracked_result)
            if len(each_tracked_result) >= 3:
                tracked_result.append(each_tracked_result[-1])

        target_objects: List[ObjectDetectionResult] = []
        for each_object in tracked_result:
            if each_object["label"] == object_name:
                if each_object["id"] in self.detected_object_ids:
                    continue
                self.detected_object_ids.append(each_object["id"])
                x1, y1, x2, y2 = each_object["box"]
                # normalize bounding box coordinates to (0, 1)
                normalized_bbox = [x1 / image_w, y1 / image_h, x2 / image_w, y2 / image_h]
                target_objects.append(ObjectDetectionResult(
                    object_name=" ".join(object_name.split("-")),
                    bounding_box=normalized_bbox,
                    tracking_id=each_object["id"],
                    x1=x1, y1=y1, x2=x2, y2=y2
                ))
        if len(target_objects) == 0:
            logger.debug(f"no {object_name} detected")
        else:
            for each_object in target_objects:
                logger.debug(f"{each_object.object_name} detected at {each_object.x1}, {each_object.y1}, {each_object.x2}, {each_object.y2}")
        return target_objects

    def detectOpenSpace(self) -> bool:
        '''
        detect if the robot is in the open space
        workaround implementation:
        - return true if the robot is in the intersection
        - also, return true if the robot is in the pre-defined open space
        '''
        open_spaces: List[Segment] = [
            Segment(
                name="open_space_1",
                coordinates=[[370, -810], [550, -810], [550, -300], [370, -300]],
                is_intersection=False, should_reverse_y=self.should_reverse_y,
                should_flip_y=self.should_flip_y,
                world_debug=self.world_debug,
                draw_color=self.draw_color
            ),
        ]
        # detect if the robot is in the intersection
        if self.detect_turning_point():
            return True

        for open_space in open_spaces:
            if self.isInIntersection(self.location.x, self.location.y, open_space):
                return True

        return False




def is_valid_intersection(intersection: TurningPointDetectionResult) -> bool:
    '''
    Determine if the detected TurningPointDetectionResult is not None and also an intersection
    '''
    if intersection is None:
        # intersection = None
        return False

    if not intersection.is_intersection:
        # intersection = None
        intersection.is_valid_intersection = False
        return False

    return True


def is_intersection_shape_correct(intersection: TurningPointDetectionResult, robot_direction: Vector2D, allowed_directions: List[Direction], not_allowed_directions: Optional[List[Direction]] = None, unknown_directions: Optional[List[Direction]] = None) -> bool:
    '''
    confirm is the shape of intersection is correct.
    this function will verify the intersection cannot go to the direction that is not allowed, and the intersection must go to the direction that is allowed.
    this function will ingore the direction that is unknown

    Parameters
    ----------
    intersection: the intersection to be confirmed
    robot_direction: the direction of the robot
    allowed_directions:  the direction which the intersection lead to. e.g. [Direction.LEFT, Direction.RIGHT, Direction.LEFT] for T-junction
    not_allowed_directions: the direction which the intersection does not lead to e.g. [Direction.FORWARD] for T-junction
    unknown_directions: the direction which the intersection may lead to.

    Examples
    --------
    # Confirm if the detected intersection is T-junction.
    >>> def execute_command():
    >>>     intersection = None
    >>>     while not intersection:
    >>>         robot_control.move_forward(SMALL_DISTANCE)
    >>>         intersection = robot_control.detect_turning_point()
    >>>         if not is_valid_intersection(intersection): continue
    >>>         if is_intersection_shape_correct(intersection, [Direction.LEFT, Direction.RIGHT, Direction.BACK], [Direction.FORWARD], []):
    >>>             print('T-junction found')
    >>>             break
    '''
    if intersection is None:
        return False

    # check if the intersection is valid
    if not is_valid_intersection(intersection):
        # intersection = None
        intersection.is_valid_intersection = False
        return False

    # check allowed directions are in the intersection
    # remove backward direction from allowed directions since it is always in the intersection
    allowed_directions = [each_direction for each_direction in allowed_directions if each_direction != Direction.BACK]
    existing_allowed_directions = []
    for each_allowed_direction in allowed_directions:
        direction_to_turn = intersection.find_specified_direction(robot_direction, each_allowed_direction)

        if direction_to_turn is not None:
            existing_allowed_directions.append(each_allowed_direction)
    if set(existing_allowed_directions) != set(allowed_directions):
        intersection.is_valid_intersection = False
        # intersection = None
        return False

    # check not allowed directions are not in the intersection
    existing_not_allowed_directions = []
    if not_allowed_directions is None:
        not_allowed_directions = []
    for each_not_allowed_direction in not_allowed_directions:
        direction_to_turn = intersection.find_specified_direction(robot_direction, each_not_allowed_direction)

        if direction_to_turn is None:
            existing_not_allowed_directions.append(each_not_allowed_direction)
    if set(existing_not_allowed_directions) != set(not_allowed_directions):
        # intersection = None
        intersection.is_valid_intersection = False
        return False

    return True


def print_position(vehicle):
    location = vehicle.get_location()
    logger.debug(f"x = {location.x:.3f}, y = {location.y:.3f}, z = {location.z:.3f}")

def print_rotation(vehicle):
    rotation = vehicle.get_transform().rotation
    logger.debug(f"pitch = {rotation.pitch:.3f}, yaw = {rotation.yaw:.3f}, roll =  {rotation.roll:.3f}")
