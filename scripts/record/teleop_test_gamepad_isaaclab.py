
import argparse
import numpy as np

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# 必须使用 GUI，不要传入 --headless
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch
from isaaclab.devices import Se3Gamepad, Se3GamepadCfg


gamepad = Se3Gamepad(
    Se3GamepadCfg(
        sim_device="cpu",
        dead_zone=0.15,
        pos_sensitivity=0.002,
        rot_sensitivity=0.0,
    )
)

print("=" * 60)
print("[GAMEPAD]")
print(gamepad)
print("=" * 60)

last_command = None

try:
    while simulation_app.is_running():

        # 更新 Omniverse 输入事件
        simulation_app.update()

        command = gamepad.advance()

        command_np = command.detach().cpu().numpy()

        # 只在输入变化时打印
        if (
            last_command is None
            or not np.allclose(command_np, last_command, atol=1e-6)
        ):
            print("[INPUT]", np.round(command_np, 5))

            last_command = command_np.copy()

finally:
    del gamepad
    simulation_app.close()
