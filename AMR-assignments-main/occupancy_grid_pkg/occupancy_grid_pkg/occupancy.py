import rclpy
from rclpy.node import Node

from nav_msgs.msg import OccupancyGrid, Odometry
from sensor_msgs.msg import LaserScan
from math import sin, cos, isinf, atan2, log, floor
import tf2_ros 
from tf_transformations import euler_from_quaternion
import numpy as np
from tf2_geometry_msgs import do_transform_point
from geometry_msgs.msg import PointStamped

def logOdds(p):
    return log(p/(1-p))

class Pose:
    def __init__(self, pose):
        # x,y,z
        self.position = np.array(
            [pose.pose.position.x, pose.pose.position.y, pose.pose.position.z])
        # theta
        self.orientation = self.quatToAngle(pose.pose.orientation)

    def quatToAngle(self, quat):
        return euler_from_quaternion([quat.x, quat.y, quat.z, quat.w])[2]

    def getOffset(self, pos2):
        translationOfft = np.linalg.norm(self.position - pos2.position)
        orientationOfft = np.abs(self.orientation - pos2.orientation)

        return translationOfft, orientationOfft

    def x(self):
        return self.position[0]

    def y(self):
        return self.position[1]

    def z(self):
        return self.position[2]

    def theta(self):
        return self.orientation

    def __str__(self):
        return f"Pose(x={self.x()}, y={self.y()}, z={self.z()}, theta={self.theta()})"

class Grid:
    def __init__(self, w:int, h:int, resolution:float, odomOfftX:float, odomOfftY:float, thresholdOccupied = 0.6, thresholdFree = 0.3) -> None:
        self.w = w
        self.h = h
        self.resolution = resolution

        self.gridW = floor(w//resolution)
        self.gridH = floor(h//resolution)

        self.matrix = np.zeros((self.gridH,self.gridW), dtype=np.float32)

        self.odomOfftX = odomOfftX
        self.odomOfftY = odomOfftY

        self._ub = logOdds(0.99)
        self._lb = logOdds(0.01)

        self.thresholdOccupied = logOdds(thresholdOccupied)
        self.thresholdFree = logOdds(thresholdFree)

    def addFromPosition(self, x:float, y:float, value:float):
        idx_x, idx_y = self.posToIdx(x,y)
        self.addFromIndex(idx_x, idx_y, value)

    def addFromIndex(self, idx_x:int, idx_y:int, value:float):
        self.matrix[idx_y, idx_x] = np.clip(self.matrix[idx_y, idx_x]+value, self._lb, self._ub) 

    def posToIdx(self, x:float, y:float):
        # the index is in the image coordinate system 
        # (origin in the top left corner, y points down, x points right)

        idx_x = (y - self.odomOfftY)//self.resolution
        idx_y = (x - self.odomOfftX)//self.resolution

        return int(idx_x), int(idx_y)
    
    def idxToPos(self, idx_x:int, idx_y:int):
        x = (idx_y * self.resolution) + self.odomOfftX
        y = (idx_x * self.resolution) + self.odomOfftY
        return x + (self.resolution*0.5), y + (self.resolution*0.5)

    def getOccupancyGrid(self) -> OccupancyGrid:
        og = OccupancyGrid()
        og.info.width = self.gridW
        og.info.height = self.gridH
        og.info.resolution = self.resolution
        og.header.frame_id = 'odom'

        formattedMatrix = np.zeros_like(self.matrix, dtype=np.int8)
        formattedMatrix[self.matrix > self.thresholdOccupied] = 100
        formattedMatrix[self.matrix < self.thresholdFree] = -100

        og.data = formattedMatrix.flatten().tolist()

        return og

class Measurements():
    def __init__(self, rosMes:LaserScan) -> None:
        self.angles = np.arange(rosMes.angle_min, rosMes.angle_max, rosMes.angle_increment)
        self.polar = rosMes.ranges
        self.range_max = rosMes.range_max
        self.angle_increment = rosMes.angle_increment

    def getCloser(self, angle):
        idx = (np.abs(self.angles - angle)).argmin()
        return self.polar[idx], self.angles[idx]
    
    def getRangeMax(self):
        return self.range_max
    
    def getAngleIncrement(self):
        return self.angle_increment

class Occupancy(Node):

    def __init__(self):
        super().__init__('occupancy_grid')
        self.subscriberOdom = self.create_subscription(
            Odometry, '/odom', self.odomCallback, 10)
        self.subscriberScan = self.create_subscription(
            LaserScan, '/scan', self.scanCallback, 10)
        self.publisher_ = self.create_publisher(OccupancyGrid, '/map', 10)

        self.updateMutex = False
        self.lastRobotPose = None

        self.minimum_travel_distance = 0.00001
        self.minimum_travel_heading = 0.00001


        self.grid = Grid(10, 10, 0.1, -1., -8.)

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        

    def inverseSensorModel(self, cellX, cellY, measurements:Measurements):
        ydiff = cellY-self.lastRobotPose.y()
        xdiff = cellX-self.lastRobotPose.x()
        r = ((xdiff)**2+(ydiff)**2)**0.5
        phi = atan2(ydiff, xdiff) - self.lastRobotPose.theta()
        
        kModule, kAngle = measurements.getCloser(phi)
        #print(f"Is r too far? {r=} while rangemax is {measurements.getRangeMax()} then phi is {phi} while kAngle {kAngle} and angleIncr is {measurements.getAngleIncrement()} ")

        #print(f"Is the cell occupied? k module is {kModule} while rangemax is {measurements.getRangeMax()} the the abs r-kmodule {abs(r - kModule)}")

        #print(f"Is the cell free? k module is {kModule} r is {r}")


        if r > measurements.getRangeMax() or abs(phi-kAngle) > measurements.getAngleIncrement()/2:
            return 0
        elif kModule < measurements.getRangeMax() and abs(r - kModule) < 0.05:
            return logOdds(0.9)
        elif r <= kModule:
            return logOdds(0.2)
        
        return 0


    def scanCallback(self, msg: LaserScan):
        if not self.updateMutex:
            return

        self.updateMutex = False

        measurements = Measurements(msg)

        gridW = self.grid.gridW
        gridH = self.grid.gridH

        for idx_y in range(gridH):
            for idx_x in range(gridW):
                x,y = self.grid.idxToPos(idx_x, idx_y)
                
                value = self.inverseSensorModel(x,y,measurements)
                self.grid.addFromIndex(idx_x, idx_y, value)
                        
        og = self.grid.getOccupancyGrid()


        self.publisher_.publish(og)
    
    def odomCallback(self, msg: Odometry):
        candidate = Pose(msg.pose)
        if self.lastRobotPose is not None:
            t, r = self.lastRobotPose.getOffset(candidate)
            
            if t < self.minimum_travel_distance and r < self.minimum_travel_heading:
                return

        self.lastRobotPose = candidate
        self.updateMutex = True



def main(args=None):
    rclpy.init(args=args)

    odm = Occupancy()

    rclpy.spin(odm)

    odm.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
