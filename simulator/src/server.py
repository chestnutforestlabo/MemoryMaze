from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from io import BytesIO
import math
import json
import time

import carla
import pickle
import os
import base64
from typing import Optional
from PIL import Image as PILImage



"""
Usage

## How to launch
```bash
$ LOCATION=museum FLOOR=5 uvicorn server:app --host 0.0.0.0 --port 8000
$ LOCATION=museum FLOOR=7 uvicorn server:app --host 0.0.0.0 --port 8000
$ LOCATION=university uvicorn server:app --host 0.0.0.0 --port 8000
$ cd /home/masaki/src/AI_Suitcase_VLN_Project/simulator/src/museum/mmaze_utils && LOCATION=university uvicorn server:app --host 0.0.0.0 --port 8000
```

## How to get the image
```python
response = requests.get("http://localhost:8000/get_next_image?x_coords=-3835.0&y_coords=288.0&angle=270&action=forward&value=1000.0")
data = response.json()

# print the coordinates and angle
print(data["x_coords"], data["y_coords"], data["angle"])

# display the image
img_data = base64.b64decode(data["image"])
img = Image.open(BytesIO(img_data))
plt.imshow(img)
plt.show()
```
"""

location = os.getenv("LOCATION", "museum")  # museum or university
floor = int(os.getenv("FLOOR", 5)) # floor number (only for museum); 5 or 7
data_path = "mmaze/mmaze_utils"

# set up the simulator, load the map and the robot model
client = carla.Client("localhost", 2000)
client.set_timeout(60.0)
world = client.get_world()

if location == "museum":
    from utils.api_museum import RobotControl, RGBCamera

    print(f"Running the server for the {floor}th floor of {location}")
    output_dir = f"api_rgb_{floor}th"
    client.load_world(f"/Game/Carla/Maps/Miraikan{floor}th/Miraikan{floor}th")

    # load the segmented map and metadata
    if not os.path.exists(f"{data_path}/floor_{floor}/segmented_map.pickle"):
        raise FileNotFoundError(f"segmented_map.pickle not found in floor_{floor}; please download the data from the box and put it in the directory mmaze_utils/floor_{floor}")
    if not os.path.exists(f"{data_path}/floor_{floor}/metadata.json"):
        raise FileNotFoundError(f"metadata.json not found in floor_{floor}; please download the data from the box and put it in the directory mmaze_utils/floor_{floor}")
    with open(f"{data_path}/floor_{floor}/segmented_map.pickle", "rb") as f:
        segmented_map = pickle.load(f)
    with open(f"{data_path}/floor_{floor}/metadata.json", "r") as f:
        metadata = json.load(f)
    print(f"metadata: {metadata}")

    x_offset = metadata["x_min"]
    y_offset = metadata["y_min"]
elif location == "university":
    from utils.api import RobotControl, RGBCamera

    with open(f"{data_path}/university/segmented_map.pickle", "rb") as f:
        segmented_map = pickle.load(f)
    with open(f"{data_path}/university/metadata.json", "r") as f:
        metadata = json.load(f)
    print(f"Running the server for the {location}")
    output_dir = "api_rgb_university"

    x_offset = metadata["y_max"]
    y_offset = metadata["x_max"]
    print(f"{x_offset=}, {y_offset=}")
else:
    raise ValueError(f"Invalid location: {location}")


os.makedirs(output_dir, exist_ok=True)
os.makedirs(f"{output_dir}/rgb", exist_ok=True)

ego_bp = world.get_blueprint_library().find('vehicle.suitcase.suitcase')
ego_bp.set_attribute('role_name', 'hero')

# initialize the robot control and state
robot_control = RobotControl(
    world=world, 
    intersections=[],
    use_lidar=False,
    use_camera=False,
    draw_color=True,
    debug=True,
    timeout=1000000,
    log_level="info",
    rgb_output_dir=output_dir
)
spectator = world.get_spectator()
camera = RGBCamera(
                world=world, 
                vehicle=spectator,
                output_dir=output_dir,
                log_location=False,
                tick=0.1,
                timeout=1000000
            )


app = FastAPI()


def is_coords_available(x_coords: float, y_coords: float) -> bool:
    """Check if the given coordinates are available.
    Args:
        x_coords (float): x coordinate
        y_coords (float): y coordinate

    Returns:
        bool: True if the coordinates are available, False otherwise
    """
    print(f"Requested coordinates: {x_coords}, {y_coords}")
    if location == "museum":
        x_coords = int(x_coords) - x_offset
        y_coords = int(y_coords) - y_offset
    elif location == "university":
        old_x_coords = x_coords
        old_y_coords = y_coords
        x_coords = int(- old_y_coords + y_offset)
        y_coords = int(- old_x_coords + x_offset)
    else:
        raise ValueError(f"Invalid location: {location}")
    print(f"Converted coordinates: {x_coords}, {y_coords}")
    
    # check x_coords and y_coords are in the segmented_map (np.ndarray)
    if x_coords < 0 or y_coords < 0:
        print(f"Requested coordinates are out of the map: {x_coords}, {y_coords}")
        return False
    if x_coords >= len(segmented_map) or y_coords >= len(segmented_map[0]):
        print(f"Requested coordinates are out of the map: {x_coords}, {y_coords}")
        return False
    # check availability
    if segmented_map[x_coords][y_coords] == 0:
        print(f"Requested coordinates are not available: {x_coords}, {y_coords}")
        return False
    return True


def get_image_from_coords_and_angle(
        x_coords: float,
        y_coords: float,
        angle: float
) -> Optional[str]:
    """Get an image from the given coordinates and angle.
    Args:
        x_coords (float): x coordinate
        y_coords (float): y coordinate
        angle (float): rotation angle in degrees

    Returns:
        str: output file path
    """
    if not is_coords_available(x_coords, y_coords):
        return None
    if location == "museum":
        location_z = 0.1
    elif location == "university":
        location_z = -1.8
    else:
        raise ValueError(f"Invalid location: {location}")
    spectator_pos = carla.Transform(carla.Location(x=x_coords / 100, y=y_coords / 100, z=location_z), carla.Rotation(0, angle, 0))
    spectator.set_transform(spectator_pos)

    filename = f"image-{x_coords}_{y_coords}_{angle}"
    try:
        camera.single_shot(filename=filename)
    #runtime error
    except RuntimeError:
        print(f"RuntimeError: Failed to get the image at {x_coords}, {y_coords}, {angle}")
        exit()
    time.sleep(0.5)  # wait for the photo to be saved; without this, the program will crash by segfault

    output_file = f"{output_dir}/rgb/{filename}.png"
    return output_file


def calculate_next_coords(x_coords: float, y_coords: float, angle: float, distance: float) -> tuple:
    """Calculate the next coordinates based on the current coordinates, angle, and distance.
    Args:
        x_coords (float): x coordinate
        y_coords (float): y coordinate
        angle (float): rotation angle in degrees
        distance (float): distance to move

    Returns:
        tuple: next coordinates
    """
    angle_rad = math.radians(angle)
    x_coords += distance * math.cos(angle_rad)
    y_coords += distance * math.sin(angle_rad)
    return x_coords, y_coords


def calculate_next_angle(angle: float, orientation: str, angle_diff: float) -> float:
    """Calculate the next angle based on the current angle, orientation, and angle difference."
    """
    if orientation == "left":
        angle -= angle_diff
    elif orientation == "right":
        angle += angle_diff
    angle = angle % 360
    return angle


@app.get("/get_next_image")
def get_next_image(
    x_coords: float = Query(..., description="X coordinate"),
    y_coords: float = Query(..., description="Y coordinate"),
    angle: float = Query(..., description="Rotation angle in degrees"),
    action: str = Query(..., description="action to take; forward, left, or right"),
    value: float = Query(..., description="value to move or rotate")
):
    """Get the next image based on the current coordinates, angle, and action.
    Args:
        x_coords (float): x coordinate
        y_coords (float): y coordinate
        angle (float): rotation angle in degrees
        action (str): action to take; forward, left, or right
        value (float): value to move or rotate
    Returns:
        dict: image in base64, x_coords, y_coords, and angle
    """
    if action == "forward":
        x_coords, y_coords = calculate_next_coords(x_coords, y_coords, angle, value)
    elif action == "left":
        angle = calculate_next_angle(angle, "left", value)
    elif action == "right":
        angle = calculate_next_angle(angle, "right", value)
        
    x_coords = round(x_coords, 5)
    y_coords = round(y_coords, 5)
    angle = round(angle, 2)

    filename = f"image-{x_coords}_{y_coords}_{angle}"
    output_file = f"{output_dir}/rgb/{filename}.png"
    if not os.path.exists(output_file):
        output_file = get_image_from_coords_and_angle(x_coords, y_coords, angle)
        if output_file is None:
            return {
                "image": None,
                "x_coords": None,
                "y_coords": None,
                "angle": None
            }
        print(f"output_file: {output_file}")
        image = PILImage.open(output_file)
        image_bytes = BytesIO()
        image.save(image_bytes, format="PNG")
        image_bytes.seek(0)

        image_base64 = base64.b64encode(image_bytes.read()).decode("utf-8")
        return {
            "image": image_base64,
            "x_coords": x_coords,
            "y_coords": y_coords,
            "angle": angle
        }
    else:
        image = PILImage.open(output_file)
        image_bytes = BytesIO()
        image.save(image_bytes, format="PNG")
        image_bytes.seek(0)

        image_base64 = base64.b64encode(image_bytes.read()).decode("utf-8")
        return {
            "image": image_base64,
            "x_coords": x_coords,
            "y_coords": y_coords,
            "angle": angle
        }


@app.get("/get_image")
def get_image(
    x_coords: float = Query(..., description="X coordinate"),
    y_coords: float = Query(..., description="Y coordinate"),
    angle: float = Query(..., description="Rotation angle in degrees")
):
    if location == "university":
        x_coords, y_coords = y_coords, x_coords # is flipped for university
    output_file = get_image_from_coords_and_angle(x_coords, y_coords, angle)
    if output_file is None:
        print(f"Coordinates not available: {x_coords}, {y_coords}")
        raise HTTPException(status_code=400, detail="Coordinates not available")
    return FileResponse(output_file, media_type="image/jpeg")
