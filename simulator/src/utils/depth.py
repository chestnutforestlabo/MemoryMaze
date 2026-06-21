import os
from typing import List, Optional

import carla
import numpy as np

# GLOBAL_FPS = 20


class DepthCamera:
    def __init__(
            self, 
            world, 
            vehicle, 
            output_dir: str, 
            log_location: bool = True, 
            tick: float = 1.0,
            wide: bool = True,
            no_save: bool = False
        ) -> None:
        self.frame = 0
        self.world = world
        self.vehicle = vehicle

        self.wide = wide
        self.no_save = no_save

        self.output_dir = f"{output_dir}/depth"
        os.makedirs(self.output_dir, exist_ok=True)

        os.makedirs(f"{self.output_dir}/raw", exist_ok=True)
        os.makedirs(f"{self.output_dir}/image", exist_ok=True)

        # set up sensor
        self.sensor = None
        self.tick = tick
        self.initialize_sensor()

        self.latest_ten_images: List[np.ndarray] = []


    def initialize_sensor(self):
        # camera setup
        # first, destroy all the sensors
        sensors = [sensor for sensor in self.world.get_actors() if sensor.type_id.startswith('sensor.camera.depth')]
        for sensor in sensors:
            sensor.destroy()
        camera_bp = self.world.get_blueprint_library().find('sensor.camera.depth')
        if self.wide:
            camera_bp.set_attribute('image_size_x', str(1600))
            camera_bp.set_attribute('image_size_y', str(720))
            camera_bp.set_attribute('fov', str(120))
        else:
            camera_bp.set_attribute('image_size_x', str(960))
            camera_bp.set_attribute('image_size_y', str(960))
            camera_bp.set_attribute('fov', str(90))
        camera_bp.set_attribute('sensor_tick', str(self.tick))

        # attach the sensor to the vehicle
        transform = carla.Transform(carla.Location(x=0, y=0, z=1.1))
        self.sensor = self.world.spawn_actor(camera_bp, transform, attach_to=self.vehicle)

    def destroy_sensor(self):
        self.sensor.destroy()

    def toggle_sensor(self):
        if self.sensor.is_listening():
            self.sensor.stop()
        else:
            print("depth camera sensor started")
            self.sensor.listen(lambda data: self.camera_callback(data))

    def single_shot(self, filename: Optional[str] = None):
        # take only one shot; do not listen
        self.sensor.listen(lambda data: self.camera_callback(data, is_single_shot=True, filename=filename))

    def camera_callback(self, image, is_single_shot=False, filename: Optional[str] = None):
        # image.convert(carla.ColorConverter.LogarithmicDepth)
        image.convert(carla.ColorConverter.Raw)

        # convert to numpy array
        array = np.frombuffer(image.raw_data, dtype=np.dtype("uint8"))
        # array = np.reshape(array, (image.height, image.width, 4))
        array = np.reshape(array, (image.width, image.height, 4))
        array = array[:, :, :3]
        
        # get distance in meters
        depth_image = np.dot(array, [65536.0, 256.0, 1.0]).astype(np.float32)  # size: (960, 960)
        depth_image /= 256**3 - 1
        depth_image *= 1000
        # clip max value to 20
        depth_image = np.clip(depth_image, 0, 20)

        # add to latest ten images; remove the oldest one if there are more than 10
        self.latest_ten_images.append(depth_image)
        if len(self.latest_ten_images) > 10:
            self.latest_ten_images.pop(0)

        if self.frame % 1 == 0:
            if filename is None:
                filename = f"{self.frame:06d}_depth"
            image.convert(carla.ColorConverter.LogarithmicDepth)
            
            if not self.no_save:
                # save image
                image.save_to_disk(f'{self.output_dir}/image/{filename}.png.lock')
                os.rename(f'{self.output_dir}/image/{filename}.png.lock', f'{self.output_dir}/image/{filename}.png')

                # save raw data
                np.save(f'{self.output_dir}/raw/{filename}.npy', depth_image)


        self.frame += 1

        if is_single_shot:
            self.sensor.stop()
