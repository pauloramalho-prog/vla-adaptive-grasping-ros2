#!/usr/bin/env python3
import tkinter as tk
import rclpy
from rclpy.node import Node
from std_msgs.msg import String

class VLAGuiPanel(Node):
    def __init__(self):
        super().__init__('vla_gui_panel')
        self.pub = self.create_publisher(String, '/vla/instruction', 10)

        self.root = tk.Tk()
        self.root.title("Controle VLA - Seleção de Copos")
        self.root.geometry("360x290")
        self.root.attributes('-topmost', True)
        self.root.configure(bg="#1e293b")

        lbl_title = tk.Label(
            self.root, text="Controle do Robô VLA",
            font=("Arial", 13, "bold"), bg="#1e293b", fg="#f8fafc"
        )
        lbl_title.pack(pady=(14, 4))

        lbl_sub = tk.Label(
            self.root, text="Clique no copo que o robô deve pegar:",
            font=("Arial", 9), bg="#1e293b", fg="#cbd5e1"
        )
        lbl_sub.pack(pady=(0, 12))

        btn_style = {"font": ("Arial", 10, "bold"), "width": 28, "height": 2, "bd": 0, "cursor": "hand2"}

        tk.Button(
            self.root, text="1. Pegar Copo PEQUENO (Vermelho)",
            bg="#dc2626", fg="white", activebackground="#b91c1c",
            command=lambda: self.send_cmd("pick up the small red cup", "Copo Pequeno (Vermelho)"),
            **btn_style
        ).pack(pady=5)

        tk.Button(
            self.root, text="2. Pegar Copo MÉDIO (Azul)",
            bg="#2563eb", fg="white", activebackground="#1d4ed8",
            command=lambda: self.send_cmd("pick up the medium blue cup", "Copo Médio (Azul)"),
            **btn_style
        ).pack(pady=5)

        tk.Button(
            self.root, text="3. Pegar Copo GRANDE (Verde)",
            bg="#16a34a", fg="white", activebackground="#15803d",
            command=lambda: self.send_cmd("pick up the large green cup", "Copo Grande (Verde)"),
            **btn_style
        ).pack(pady=5)

        self.status_var = tk.StringVar(value="Aguardando modelo VLA carregar (8s)...")
        lbl_status = tk.Label(
            self.root, textvariable=self.status_var,
            font=("Arial", 8, "italic"), bg="#1e293b", fg="#fbbf24"
        )
        lbl_status.pack(pady=(10, 5))

    def send_cmd(self, instruction_text, label_pt):
        msg = String()
        msg.data = instruction_text
        self.pub.publish(msg)
        self.status_var.set(f"Comando enviado: {label_pt}")

    def run(self):
        self.root.mainloop()

def main():
    rclpy.init()
    gui = VLAGuiPanel()
    try:
        gui.run()
    finally:
        gui.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
