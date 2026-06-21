import json
import os, sys
from typing import List, Optional

import carla
import numpy as np
from PIL import Image
import time
import psutil
from datetime import datetime

# GLOBAL_FPS = 20


def kill_process_by_name(name):
    """指定された名前を含むプロセスを終了させる"""
    kill_count = 0
    for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
        if name in proc.info['cmdline']:
            print(f"Killing {name}...")
            proc.kill()
            kill_count += 1
    if kill_count == 0:
        print(f"No process named {name} found.")
    else:
        print(f"Killed {kill_count} processes named {name}.")


class RGBCamera:
    def __init__(
            self, 
            world, 
            vehicle,
            output_dir: str, 
            example_id: Optional[int] = None,
            log_location: bool = True, 
            tick: float = 1.0,
            wide: bool = False,
            timeout=35,  # minutes
            route_idx: Optional[int] = None,
            use_spectator_camera: bool = False,
            no_save: bool = False
        ) -> None:
        self.frame = 0
        self.world = world
        self.vehicle = vehicle
        self.latest_image: Optional[Image.Image] = None
        self.latest_ten_images: List[Image.Image] = []
        self.latest_ten_frames: List[int] = []
        self.timeout = timeout
        self.route_idx = route_idx
        self.use_spectator_camera = use_spectator_camera
        self.no_save = no_save

        self.wide = wide

        self.example_id = example_id

        self.start = time.time()

        self.location_log: List[List[float, float]] = []

        self.rgb_output_dir = f"{output_dir}/rgb"
        self.output_dir = output_dir
        
        os.makedirs(self.rgb_output_dir, exist_ok=True)

        # set up world
        # self.world.apply_settings(carla.WorldSettings(
        #     no_rendering_mode=False,
        #     fixed_delta_seconds=1.0 / GLOBAL_FPS,
        # ))

        # set up sensor
        self.sensor = None
        self.tick = tick
        self.log_location = log_location
        self.initialize_sensor()

        # set up object (door) enabling/disabling
        self.target_object = []
        self.target_coords = [-15, 2.57]
        self.disabled_objects = False


    def initialize_sensor(self):
        # camera setup
        # first, destroy all the sensors
        print("initialize RGB camera sensor")
        sensors = [sensor for sensor in self.world.get_actors() if sensor.type_id.startswith('sensor.camera.rgb')]
        for sensor in sensors:
            sensor.destroy()
        
        # front camera
        print("setup front camera")
        camera_bp = self.world.get_blueprint_library().find('sensor.camera.rgb')
        if self.wide:
            camera_bp.set_attribute('image_size_x', str(1600))
            camera_bp.set_attribute('image_size_y', str(720))
            camera_bp.set_attribute('fov', str(120))
        else:
            camera_bp.set_attribute('image_size_x', str(960))
            camera_bp.set_attribute('image_size_y', str(960))
            # camera_bp.set_attribute('image_size_x', str(2000))
            # camera_bp.set_attribute('image_size_y', str(2000))
            camera_bp.set_attribute('fov', str(90))
        camera_bp.set_attribute('sensor_tick', str(self.tick))
        camera_bp.set_attribute('motion_blur_intensity', '0.0')
        # camera_bp.set_attribute('shutter_speed', '50000')

        # attach the sensor to the vehicle
        transform = carla.Transform(carla.Location(x=0, y=0, z=1.1))
        self.sensor = self.world.spawn_actor(camera_bp, transform, attach_to=self.vehicle)
        self.sensor.name = "front_camera"

        self.sensors = [self.sensor]

        if self.use_spectator_camera:
            # set up spectator-view camera
            spectotar_camera = self.world.get_blueprint_library().find('sensor.camera.rgb')
            spectotar_camera.set_attribute('image_size_x', str(960))
            spectotar_camera.set_attribute('image_size_y', str(960))
            spectotar_camera.set_attribute('fov', str(90))
            spectotar_camera.set_attribute('sensor_tick', str(self.tick))
            transform = carla.Transform(carla.Location(x=-1.5, y=0, z=1), carla.Rotation(pitch=-10, yaw=0, roll=0))
            self.spectator_sensor = self.world.spawn_actor(spectotar_camera, transform, attach_to=self.vehicle)
            self.spectator_sensor.name = "spectator_camera"
            self.sensors.append(self.spectator_sensor)


    def destroy_sensor(self):
        for sensor in self.sensors:
            sensor.destroy()

    def toggle_sensor(self):
        for i, sensor in enumerate(self.sensors):
            if sensor.is_listening():
                sensor.stop()
            else:
                print(f"RGB camera sensor ({sensor.name}) started")
                if sensor.name == "front_camera":
                    sensor.listen(lambda data: self.camera_callback(data))
                else:
                    sensor.listen(lambda data: self.simple_camera_callback(data, cameraname=sensor.name))

    def single_shot(self, filename: Optional[str] = None):
        # take only one shot; do not listen
        self.sensor.listen(lambda data: self.camera_callback(data, is_single_shot=True, filename=filename))
    
    def toggle_door(self):
        if self.route_idx == 5:
            env_objects = self.world.get_environment_objects()
            
            if len(self.target_object) == 0:
                # toggle door for route 5, which requires door-through navigation
                target_names = ["Body532_60", "Body533_62", "Window11_7"]
                target_object = []
                for obj in env_objects:
                    for each_name in target_names:
                        if each_name in obj.name:
                            target_object.append(obj)
                self.target_object = target_object
            
            current_location = self.vehicle.get_location()
            current_x, current_y = current_location.x, current_location.y
            # if the vehicle is in 1m range from the target, toggle the door
            if np.linalg.norm([current_x - self.target_coords[0], current_y - self.target_coords[1]]) < 1:
                for target_obj in self.target_object:
                    target_ids = set([target_obj.id])
                    self.world.enable_environment_object(target_ids, False)
                self.disabled_objects = True
            else:
                if self.disabled_objects:
                    for target_obj in self.target_object:
                        target_ids = set([target_obj.id])
                        self.world.enable_environment_object(target_ids, True)
                    self.disabled_objects = False
    
    def convert_to_pil(self, image: carla.Image) -> Image.Image:
        image.convert(carla.ColorConverter.Raw)

        # convert to numpy array
        array = np.frombuffer(image.raw_data, dtype=np.dtype("uint8"))
        array = np.reshape(array, (image.height, image.width, 4))
        array = array[:, :, :3]
        array = array[:, :, ::-1]
        pil_image = Image.fromarray(array, "RGB")
        return pil_image
    
    def save_image(self, image: carla.Image, save_dir: str, filename: str):
        """Save the image to the file, creating lock file first and renaming it to make sure the file is not corrupted

        Args:
            image (carla.Image): image to be saved
            filename (str): filename to save; without extension
        """
        # check if the file contains the extension
        if self.no_save:
            return
        if filename.endswith(".png") or filename.endswith(".jpg"):
            filename = filename.split(".")[0]
        
        lock_filename = f"{filename}.png.lock"
        png_filename = f"{filename}.png"

        image.save_to_disk(f'{save_dir}/{lock_filename}')
        os.rename(f'{save_dir}/{lock_filename}', f'{save_dir}/{png_filename}')

    def camera_callback(self, image, is_single_shot=False, filename: Optional[str] = None,):
        """Callback function for camera sensor

        Args:
            image (carla.Image): image data delivered from the sensor
            is_single_shot (bool, optional): if True, the sensor stops immediately after taking the shot. Defaults to False.
            filename (Optional[str], optional): if not None, the image will be saved to the file with the name. Else, the image name will be the frame number. Defaults to None.
        """
        # convert to PIL image
        self.latest_image = self.convert_to_pil(image)

        # add to latest ten images; remove the oldest one if there are more than 10
        self.latest_ten_images.append(self.latest_image)
        self.latest_ten_frames.append(self.frame)
        if len(self.latest_ten_images) > 10:
            self.latest_ten_images.pop(0)
            self.latest_ten_frames.pop(0)

        if self.frame % 1 == 0:
            if filename is None:
                filename = f"{self.frame:06d}"
            if not self.no_save:
                self.save_image(image, self.rgb_output_dir, filename)

            # update location log
            if self.log_location:
                # location = self.vehicle.get_location()
                if self.vehicle.is_alive:
                    transform = self.vehicle.get_transform()
                    location = transform.location
                    rotation = transform.rotation

                    # if the robot is fallen down, destroy the vehicle
                    if rotation.roll > 30 or rotation.pitch > 30:
                        print(f"Vehicle is fallen down. Roll: {rotation.roll}, Pitch: {rotation.pitch}")
                        # send SIGKILLf to this process
                        # this is a workaround to send SIGKILL to the parent process
                        # since we need to differentiate normal failure and this fall-down failure
                        psutil.Process(os.getpid()).kill()
                    if rotation.roll < -30 or rotation.pitch < -30:
                        print(f"Vehicle is fallen down. Roll: {rotation.roll}, Pitch: {rotation.pitch}")
                        # send SIGKILL to this process
                        # this is a workaround to send SIGKILL to the parent process
                        # since we need to differentiate normal failure and this fall-down failure
                        psutil.Process(os.getpid()).kill()

                    current_transform = [location.x, location.y, location.z, rotation.pitch, rotation.yaw, rotation.roll]
                    self.location_log.append(current_transform)
                    # save location log to file
                    if not self.no_save:
                        with open(f"{self.rgb_output_dir}/location_log.json", "w") as f:
                            json.dump(self.location_log, f)
        
        # set timeout (35 minutes)
        elapsed_time = time.time() - self.start
        if elapsed_time > self.timeout * 60:
            # stop program
            print(f"Timeout: elapsed time is {elapsed_time / 60}M {elapsed_time % 60}S")
            # send SIGKILL to "run.py" process
            # add TIMEOUT ERROR to log file (output_{index}.log)
            if not self.no_save:
                with open(f"{self.output_dir}/output_{self.example_id}.log", "a") as f:
                    f.write(f"{datetime.now()}: TIMEOUT ERROR\n")
            psutil.Process(os.getpid()).kill()
        
        self.toggle_door()

        self.frame += 1

        if is_single_shot:
            self.sensor.stop()
        #     self.destroy_sensor()

    def simple_camera_callback(self, image, cameraname: str):
        """Simple callback function for camera sensor; no logging, no timeout error

        Args:
            image (carla.Image): image data delivered from the sensor
            cameraname (str): name of the camera
        """
        save_dir = f"{self.output_dir}/{cameraname}"
        os.makedirs(save_dir, exist_ok=True)

        if self.frame % 1 == 0:
            filename = f"{self.frame:06d}"
            self.save_image(image, save_dir, filename)