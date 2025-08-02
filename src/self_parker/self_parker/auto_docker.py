import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import cv2.aruco as aruco
import numpy as np
from std_msgs.msg import Int32, Float32MultiArray
from geometry_msgs.msg import Pose, Twist
from scipy.spatial.transform import Rotation as R
import random
import pickle
import os
from math import sin
import csv
# -------- Q-Learning Agent --------

class QLearningAgent:
    def __init__(self, actions, q_table_file='q_table.pkl'):
        self.q_table = {}
        self.actions = actions
        self.alpha = 0.1
        self.gamma = 0.95
        self.epsilon = 0.3
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.995
        self.q_table_file = q_table_file
        self.load_q_table()

    def get_q(self, state, action):
        return self.q_table.get((state, action), 0.0)

    def choose_action(self, state):
        if random.random() < self.epsilon:
            return random.choice(self.actions)
        else:
            q_values = [self.get_q(state, a) for a in self.actions]
            max_q = max(q_values)
            best_actions = [a for a, q in zip(self.actions, q_values) if q == max_q]
            return random.choice(best_actions)

    def learn(self, state, action, reward, next_state):
        q_current = self.get_q(state, action)
        q_next_max = max([self.get_q(next_state, a) for a in self.actions])
        self.q_table[(state, action)] = q_current + self.alpha * (reward + self.gamma * q_next_max - q_current)
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        self.save_q_table()

    def save_q_table(self):
        with open(self.q_table_file, 'wb') as f:
            pickle.dump(self.q_table, f)

    def load_q_table(self):
        if os.path.exists(self.q_table_file):
            with open(self.q_table_file, 'rb') as f:
                self.q_table = pickle.load(f)

    def export_q_table_to_csv(self, filename='q_table_export.csv'):
        with open(filename, mode='w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['Distance_Bin', 'Angle_Bin', 'Rear_Bin', 'Action', 'Q_Value'])
            for (state, action), q_value in self.q_table.items():
                d_bin, a_bin, r_bin = state
                writer.writerow([d_bin, a_bin, r_bin, action, q_value])


# -------- CSP Constraints --------

class CSPConstraintChecker:
    def __init__(self, distance_target=0.30, angle_tolerance=7.0, distance_tolerance=0.01, rear_angle_tolerance=7.0, rear_tolerance = 0.01, robot_length=0.43):
        self.distance_target = distance_target
        self.angle_tolerance = angle_tolerance
        self.distance_tolerance = distance_tolerance
        self.rear_angle_tolerance = rear_angle_tolerance
        self.rear_tolerance = rear_tolerance
        self.robot_length = robot_length

    def is_valid(self, distance, angle, rear_angle, action, rear_offset):
        aligned_front = abs(angle) < self.angle_tolerance
        aligned_rear = abs(rear_angle) < self.rear_angle_tolerance
        rear_centered = abs(rear_offset) < self.rear_tolerance
        at_target_distance = abs(distance - self.distance_target) < self.distance_tolerance
        too_far = distance > self.distance_target + self.distance_tolerance
        too_close_to_turn = distance < self.robot_length+self.distance_target

        if action == 'stop':
            return aligned_front and aligned_rear and rear_centered and at_target_distance

        if too_close_to_turn and not rear_centered:
            return action == 'reverse'

        if action == 'forward':
            return aligned_front and rear_centered and too_far

        if action == 'reverse':
            can_forward = aligned_front and too_far
            can_turn = angle < -self.angle_tolerance or angle > self.angle_tolerance
            return not (can_forward or can_turn)

        if 'left' in action:
            return angle < -self.angle_tolerance and rear_centered

        if 'right' in action:
            return angle > self.angle_tolerance and rear_centered

        return True

# -------- Bayesian Heuristic --------

class SimpleBayesianModel:
    def __init__(self, distance_target=0.30):
        self.distance_target = distance_target

    def estimate_success_probability(self, distance, angle, action):
        base_success = 0.5
        if action == 'stop':
            if abs(distance - self.distance_target) < 0.01 and abs(angle) < 5:
                return 0.95
            else:
                return 0.2
        elif action == 'forward':
            return max(0.3, 0.6 - abs(angle) / 90.0)
        elif action == 'reverse':
            return max(0.3, 0.4 - abs(angle) / 90.0)
        elif 'turn' in action:
            return 0.5
        return base_success

# -------- ArUco Detector Node --------

class ArucoDetector(Node):
    def __init__(self):
        super().__init__('aruco_detector')
        self.bridge = CvBridge()

        self.cam_matrix = np.array([[911.376, 0.0, 636.445],
                                    [0.0, 911.104, 374.949],
                                    [0.0, 0.0, 1.0]])
        self.dist_coeffs = np.zeros((5,))
        self.marker_length = 0.2

        self.bot_length = 0.43
        self.camera_target_distance = 0.30

        self.subscription = self.create_subscription(
            Image, '/camera/camera/color/image_raw', self.image_callback, 10)

        self.id_pub = self.create_publisher(Int32, '/aruco/id', 10)
        self.pose_pub = self.create_publisher(Pose, '/aruco/pose', 10)
        self.angle_pub = self.create_publisher(Float32MultiArray, '/aruco/angle', 10)
        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)

        self.q_agent = QLearningAgent(actions=[
            'forward', 'reverse',
            'turn_left_small', 'turn_left_medium', 'turn_left_large',
            'turn_right_small', 'turn_right_medium', 'turn_right_large',
            'stop'
        ])
        self.csp_checker = CSPConstraintChecker(distance_target=self.camera_target_distance, robot_length=self.bot_length)
        self.bayes_model = SimpleBayesianModel(distance_target=self.camera_target_distance)
        self.last_action = None

    def discretize_state(self, distance, angle, rear_angle):
        d_bin = int(distance * 100)
        a_bin = int(angle // 10)
        r_bin = int(rear_angle // 10)
        return (d_bin, a_bin, r_bin)

    def calculate_rear_alignment_error(self, tvec_corrected, rvec, bot_length):
        rotation_matrix, _ = cv2.Rodrigues(rvec)
        heading = np.arctan2(rotation_matrix[0,2], rotation_matrix[2,2])
        x_cam, z_cam = tvec_corrected[0], tvec_corrected[2]
        x_rear = x_cam - bot_length * np.sin(heading)
        z_rear = z_cam - bot_length * np.cos(heading)
        rear_to_marker_angle = np.arctan2(-x_rear, -z_rear)
        rear_alignment_error = np.degrees(((rear_to_marker_angle - heading + np.pi) % (2*np.pi)) - np.pi)
        return rear_alignment_error

    def normalize_angle(self, angle_rad):
        return (angle_rad + np.pi) % (2 * np.pi) - np.pi

    def image_callback(self, msg):
        try:
            image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
            parameters = aruco.DetectorParameters()
            corners, ids, _ = aruco.detectMarkers(gray, aruco_dict, parameters=parameters)

            if ids is not None:
                rvecs, tvecs, _ = aruco.estimatePoseSingleMarkers(
                    corners, self.marker_length, self.cam_matrix, self.dist_coeffs)

                for i in range(len(ids)):
                    tvec = tvecs[i][0]
                    camera_offset = np.array([-0.035, 0.0, 0.0])
                    tvec_corrected = tvec + camera_offset

                    distance = np.linalg.norm(tvec_corrected)
                    angle = np.degrees(np.arctan2(tvec_corrected[0], tvec_corrected[2]))
                    rear_angle_error = self.calculate_rear_alignment_error(tvec_corrected, rvecs[i][0], self.bot_length)

                    rear_center_off = distance*sin(np.radians(angle)) + self.bot_length*sin(np.radians(rear_angle_error))
                    current_state = self.discretize_state(distance, angle, rear_angle_error)
                    action = self.q_agent.choose_action(current_state)

                    valid = self.csp_checker.is_valid(distance, angle, rear_angle_error, action, rear_center_off)
                    reward = 0

                    if not valid:
                        reward -= 10
                        if abs(angle) > self.csp_checker.angle_tolerance:
                            action = 'turn_left_small' if angle < 0 else 'turn_right_small'
                        elif abs(rear_angle_error) > self.csp_checker.rear_angle_tolerance:
                            action = 'turn_left_small' if rear_angle_error < 0 else 'turn_right_small'
                        elif distance > self.csp_checker.distance_target + self.csp_checker.distance_tolerance:
                            action = 'forward'
                        else:
                            action = 'reverse'

                    if (self.last_action in ['forward', 'reverse'] and
                        action in ['forward', 'reverse'] and
                        action != self.last_action):
                        reward -= 3
                    if self.last_action == 'reverse' and action == 'reverse':
                        reward -= 2

                    prob_success = self.bayes_model.estimate_success_probability(distance, angle, action)

                    twist = Twist()
                    if action == 'forward':
                        twist.linear.x = 0.1
                        reward += prob_success * 10
                    elif action == 'reverse':
                        twist.linear.x = -0.1
                        reward += prob_success * 7
                    elif action.startswith('turn_left') or action.startswith('turn_right'):
                        twist.angular.z = self.get_turn_speed(action)
                        reward += prob_success * 5
                    elif action == 'stop':
                        twist.linear.x = 0.0
                        twist.angular.z = 0.0
                        reward += prob_success * 20

                    twist.linear.x = np.clip(twist.linear.x, -0.1, 0.1)
                    twist.angular.z = np.clip(twist.angular.z, -0.5, 0.5)

                    next_state = self.discretize_state(distance, angle, rear_angle_error)
                    self.q_agent.learn(current_state, action, reward, next_state)
                    self.cmd_vel_pub.publish(twist)

                    self.last_action = action

                    id_msg = Int32()
                    id_msg.data = int(ids[i][0])
                    self.id_pub.publish(id_msg)

                    pose = Pose()
                    pose.position.x = tvec[0]
                    pose.position.y = tvec[1]
                    pose.position.z = tvec[2]
                    quat = R.from_rotvec(rvecs[i][0]).as_quat()
                    pose.orientation.x = quat[0]
                    pose.orientation.y = quat[1]
                    pose.orientation.z = quat[2]
                    pose.orientation.w = quat[3]
                    self.pose_pub.publish(pose)

                    angle_msg = Float32MultiArray()
                    angle_msg.data = [distance, angle, rear_angle_error]
                    self.angle_pub.publish(angle_msg)

                    self.get_logger().info(
                        f"[ArUco] ID: {int(ids[i][0])} | Distance: {distance:.2f} m | Angle: {angle:.2f}° | RearAngle: {rear_angle_error:.2f}°"
                    )
                    self.get_logger().info(
                        f"[Q] Action: {action}, Reward: {reward:.2f}, SuccessProb: {prob_success:.2f}"
                    )

            cv2.imshow("Aruco Detection", image)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                rclpy.shutdown()

        except Exception as e:
            self.get_logger().error(f"Error in image_callback: {e}")

    def get_turn_speed(self, action):
        speeds = {
            'turn_left_small': +0.08,
            'turn_left_medium': +0.1,
            'turn_left_large': +0.15,
            'turn_right_small': -0.08,
            'turn_right_medium': -0.1,
            'turn_right_large': -0.15
        }
        return speeds.get(action, 0.0)

def main(args=None):
    rclpy.init(args=args)
    node = ArucoDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
        cv2.destroyAllWindows()

if __name__ == '__main__':
    main()