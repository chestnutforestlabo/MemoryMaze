
import carla
import numpy as np
import open3d as o3d
from matplotlib import cm
import os
from datetime import datetime

VIRIDIS = np.array(cm.get_cmap('plasma').colors)
VID_RANGE = np.linspace(0.0, 1.0, VIRIDIS.shape[0])
GLOBAL_FPS = 10


class LidarSensor:
    def __init__(
            self, world, vehicle, rgb_sensor, output_dir,
            no_save: bool = False
        ) -> None:
        self.vis = None
        self.no_save = no_save
        # self.initialize_window()

        # set up world
        self.world = world
        self.world.apply_settings(carla.WorldSettings(
            no_rendering_mode=False,
            # synchronous_mode=True,
            fixed_delta_seconds=1.0 / GLOBAL_FPS,
        ))

        # set up sensor
        self.vehicle = vehicle
        self.sensor = None
        self.initialize_sensor()

        self.point_list = o3d.geometry.PointCloud()
        self.output_dir = f"{output_dir}/lidar"
        os.makedirs(self.output_dir, exist_ok=True)
        
        self.frame = rgb_sensor.frame
        self.rgb_sensor = rgb_sensor
        self.latest_frame = -1

    def initialize_window(self):
        # setup visualizer
        self.vis = o3d.visualization.Visualizer()
        self.vis.create_window(
            width=600,
            height=400,
            left=0,
            top=0,
            window_name="Lidar",
            visible=True,
        )
        self.vis.get_render_option().background_color = np.asarray([0.05, 0.05, 0.05])
        self.vis.get_render_option().point_size = 1.0
        print("window initialized")

    def initialize_sensor(self):
        # lidar setup
        # first, destroy all the other lidar sensors
        sensors = [sensor for sensor in self.world.get_actors() if sensor.type_id.startswith('sensor.lidar')]
        for sensor in sensors:
            # print(f"destroying sensor {sensor}")
            sensor.destroy()
        lidar_sensor = self.world.get_blueprint_library().find('sensor.lidar.ray_cast')

        # setup the sensor
        # lidar_sensor.set_attribute('channels',str(256))
        lidar_sensor.set_attribute('channels',str(64))
        lidar_sensor.set_attribute('points_per_second',str(560000))
        lidar_sensor.set_attribute('rotation_frequency', str(GLOBAL_FPS))
        lidar_sensor.set_attribute("upper_fov", str(20))
        lidar_sensor.set_attribute("lower_fov", str(-30))
        lidar_sensor.set_attribute('range',str(10))
        # lidar_sensor.set_attribute('sensor_tick', str(1.0 / GLOBAL_FPS))
        lidar_sensor.set_attribute('sensor_tick', str(1.0))

        # attach the sensor to the vehicle
        transform = carla.Transform(carla.Location(x=0.2, z=0.2))
        self.sensor = self.world.spawn_actor(lidar_sensor, transform, attach_to=self.vehicle)
        print(f"sensor initialized at {self.sensor.get_transform()}")

    def toggle_sensor(self):
        if self.sensor.is_listening():
            self.sensor.stop()
        else:
            print("sensor started")
            self.sensor.listen(lambda data: self.lidar_callback(data))

    def destroy(self):
        self.sensor.destroy()
        self.vis.destroy_window()

    # def update_window(self):
    #     if self.frame == 2:
    #         self.vis.add_geometry(self.point_list)
    #     self.vis.update_geometry(self.point_list)
    #     self.vis.poll_events()
    #     self.vis.update_renderer()
    #     # print(f"[{time.time() - start}] frame = {frame}")
    #     self.frame += 1

    def lidar_callback(self, point_cloud):
        """Prepares a point cloud with intensity
        colors ready to be consumed by Open3D"""
        self.frame = self.rgb_sensor.frame

        if self.latest_frame == self.frame:
            return
        
        data = np.copy(np.frombuffer(point_cloud.raw_data, dtype=np.dtype('f4')))
        data = np.reshape(data, (int(data.shape[0] / 4), 4))

        # Isolate the intensity and compute a color for it
        intensity = data[:, -1]
        intensity_col = 1.0 - np.log(intensity) / np.log(np.exp(-0.004 * 100))
        int_color = np.c_[
            np.interp(intensity_col, VID_RANGE, VIRIDIS[:, 0]),
            np.interp(intensity_col, VID_RANGE, VIRIDIS[:, 1]),
            np.interp(intensity_col, VID_RANGE, VIRIDIS[:, 2])]

        # Isolate the 3D data
        points = data[:, :-1]

        # We're negating the y to correclty visualize a world that matches
        # what we see in Unreal since Open3D uses a right-handed coordinate system
        points[:, :1] = -points[:, :1]

        self.point_list.points = o3d.utility.Vector3dVector(points)
        self.point_list.colors = o3d.utility.Vector3dVector(int_color)

        # save the point cloud to a file
        if not self.no_save:
            o3d.io.write_point_cloud(f"{self.output_dir}/lidar_{self.frame:06d}.ply", self.point_list)


