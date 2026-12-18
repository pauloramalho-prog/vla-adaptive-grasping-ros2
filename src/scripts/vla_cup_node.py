#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
from geometry_msgs.msg import PoseStamped
from cv_bridge import CvBridge
import cv2
import numpy as np
import torch
from transformers import CLIPProcessor, CLIPModel
from PIL import Image as PILImage

class VLACupGraspNode(Node):
    def __init__(self):
        super().__init__('vla_cup_grasp_node')
        self.bridge = CvBridge()
        self.latest_image = None
        self.instruction = "pick up the small red cup"

        self.get_logger().info("Carregando modelo VLA (CLIP) em CPU...")
        self.model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        self.processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        self.get_logger().info("VLA pronto para os 3 tamanhos de copo!")

        self.create_subscription(Image, '/camera/image_raw', self.image_cb, 10)
        self.create_subscription(String, '/vla/instruction', self.instr_cb, 10)
        self.action_pub = self.create_publisher(PoseStamped, '/vla/grasp_action', 10)
        self.timer = self.create_timer(1.0, self.control_loop)

    def instr_cb(self, msg: String):
        self.instruction = msg.data
        self.get_logger().info(f">>> Nova instrução: '{self.instruction}'")

    def image_cb(self, msg: Image):
        self.latest_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='rgb8')

    def segment_cup_candidates(self, rgb_img):
        hsv = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2HSV)
        masks = [
            cv2.inRange(hsv, (0, 120, 70), (10, 255, 255)) | cv2.inRange(hsv, (170, 120, 70), (180, 255, 255)),
            cv2.inRange(hsv, (95, 120, 70), (130, 255, 255)),
            cv2.inRange(hsv, (40, 120, 70), (85, 255, 255))
        ]
        candidates = []
        for m in masks:
            contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                x, y, w, h = cv2.boundingRect(cnt)
                if w > 4 and h > 4:
                    pad = 8
                    crop = rgb_img[max(0, y-pad):y+h+pad, max(0, x-pad):x+w+pad]
                    candidates.append((x, y, w, h, crop))
        return candidates

    def control_loop(self):
        if self.latest_image is None:
            return
        candidates = self.segment_cup_candidates(self.latest_image)
        if not candidates:
            return

        crops = [PILImage.fromarray(c[4]) for c in candidates]
        inputs = self.processor(text=[self.instruction], images=crops, return_tensors="pt", padding=True)
        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = outputs.logits_per_text.softmax(dim=1)[0]

        best_idx = int(torch.argmax(probs).item())
        x, y, w, h, _ = candidates[best_idx]
        confidence = float(probs[best_idx].item())

        img_h, img_w, _ = self.latest_image.shape
        norm_x = (x + w / 2.0) / img_w - 0.5
        norm_y = (y + h / 2.0) / img_h - 0.5

        target_x = 0.52 - norm_y * 0.25
        target_y = -norm_x * 0.65
        target_z = 0.75
        gripper_width = float(np.clip((w / img_w) * 0.65, 0.045, 0.095))

        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = f"gripper_width:{gripper_width:.4f}|conf:{confidence:.2f}"
        msg.pose.position.x = target_x
        msg.pose.position.y = target_y
        msg.pose.position.z = target_z
        msg.pose.orientation.w = 1.0
        self.action_pub.publish(msg)

        self.get_logger().info(
            f"[VLA] '{self.instruction}' ({confidence*100:.1f}%) | "
            f"Copo={w}x{h}px -> Y={target_y:.2f} | Garra={gripper_width*100:.1f}cm"
        )

def main():
    rclpy.init()
    node = VLACupGraspNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
