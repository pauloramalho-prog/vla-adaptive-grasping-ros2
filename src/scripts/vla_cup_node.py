#!/usr/bin/env python3
import time, psutil, rclpy, cv2, torch
import numpy as np
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
from geometry_msgs.msg import PoseStamped
from cv_bridge import CvBridge
from transformers import CLIPProcessor, CLIPModel
from PIL import Image as PILImage

class AdaptivePerceptionNode(Node):
    def __init__(self):
        super().__init__('vla_cup_grasp_node')
        self.declare_parameter('mode', 'clip_bt')
        self.declare_parameter('noise_std', 0.0)
        self.declare_parameter('brightness_delta', 0.0)
        self.mode = self.get_parameter('mode').value
        self.noise_std = float(self.get_parameter('noise_std').value)
        self.brightness_delta = float(self.get_parameter('brightness_delta').value)
        self.bridge = CvBridge()
        self.latest_image = None
        self.instruction = None
        self.pending_request = False
        self.process = psutil.Process()
        self.process.cpu_percent(interval=None)
        if self.mode == 'clip_bt':
            self.model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
            self.processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        else:
            self.model = self.processor = None
        self.create_subscription(Image, '/camera/image_raw', self.image_cb, 10)
        self.create_subscription(String, '/vla/instruction', self.instr_cb, 10)
        self.action_pub = self.create_publisher(PoseStamped, '/vla/grasp_action', 10)
        self.timer = self.create_timer(0.1, self.control_loop)

    def instr_cb(self, msg: String):
        self.instruction = msg.data
        self.pending_request = True

    def image_cb(self, msg: Image):
        img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='rgb8').astype(np.float32)
        if self.brightness_delta != 0.0: img += self.brightness_delta
        if self.noise_std > 0.0: img += np.random.normal(0.0, self.noise_std, img.shape)
        self.latest_image = np.clip(img, 0, 255).astype(np.uint8)

    def segment_candidates(self, rgb_img):
        hsv = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2HSV)
        specs = [
            ('red', cv2.inRange(hsv, (0, 110, 60), (12, 255, 255)) | cv2.inRange(hsv, (168, 110, 60), (180, 255, 255))),
            ('blue', cv2.inRange(hsv, (95, 110, 60), (130, 255, 255))),
            ('green', cv2.inRange(hsv, (40, 110, 60), (85, 255, 255))),
        ]
        cands = []
        for cname, mask in specs:
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in cnts:
                x, y, w, h = cv2.boundingRect(cnt)
                if w >= 6 and h >= 6:
                    crop = rgb_img[max(0, y-8):y+h+8, max(0, x-8):x+w+8]
                    cands.append((cname, x, y, w, h, crop))
        return cands

    def select_candidate(self, cands):
        if self.mode == 'clip_bt':
            crops = [PILImage.fromarray(c[5]) for c in cands]
            inputs = self.processor(text=[self.instruction], images=crops, return_tensors="pt", padding=True)
            with torch.no_grad():
                probs = self.model(**inputs).logits_per_text.softmax(dim=1)[0]
            idx = int(torch.argmax(probs).item())
            return cands[idx], float(probs[idx].item())
        instr = self.instruction.lower()
        tcol = next((c for c in ('red', 'blue', 'green') if c in instr), 'red')
        match = [c for c in cands if c[0] == tcol]
        return (match[0] if match else cands[0]), 1.0

    def control_loop(self):
        if not self.pending_request or self.latest_image is None or self.instruction is None: return
        self.pending_request = False
        t0 = time.perf_counter()
        cands = self.segment_candidates(self.latest_image)
        if not cands: return
        (cname, x, y, w, h, _), conf = self.select_candidate(cands)
        ih, iw, _ = self.latest_image.shape
        nx, ny = (x + w / 2.0) / iw - 0.5, (y + h / 2.0) / ih - 0.5
        dx = 0.51 / max(np.tan(0.72 + ny * 1.047), 0.25)
        tx = 0.12 + dx
        span = 2.0 * np.hypot(dx, 0.51) * np.tan(1.047 / 2.0)
        ty = -nx * span
        if self.mode == 'fixed_min': gw = 0.065
        elif self.mode == 'fixed_max': gw = 0.095
        elif self.mode == 'lookup_table': gw = {'red': 0.058, 'blue': 0.078, 'green': 0.095}.get(cname, 0.078)
        else: gw = float(np.clip((w / iw) * span + 0.008, 0.035, 0.095))
        lat, cpu = (time.perf_counter() - t0) * 1000.0, self.process.cpu_percent(interval=None)
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = f"gripper_width:{gw:.4f}|conf:{conf:.4f}|lat_ms:{lat:.2f}|cpu_pct:{cpu:.1f}"
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z, msg.pose.orientation.w = float(tx), float(ty), 0.75, 1.0
        self.action_pub.publish(msg)

def main():
    rclpy.init(); node = AdaptivePerceptionNode(); rclpy.spin(node); node.destroy_node(); rclpy.shutdown()

if __name__ == '__main__': main()
