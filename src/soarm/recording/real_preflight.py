"""Inventory real collection prerequisites without opening motor ports or streams."""

import argparse
from datetime import datetime, timezone
import glob
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys


def inventory():
    patterns = ("/dev/serial/by-id/*", "/dev/ttyACM*", "/dev/ttyUSB*",
                "/dev/v4l/by-id/*", "/dev/video*")
    devices = {p: os.path.realpath(p) for pattern in patterns
               for p in sorted(glob.glob(pattern))}
    packages = {}
    for name in ("lerobot", "pyrealsense2", "cv2", "serial"):
        spec = importlib.util.find_spec(name)
        packages[name] = spec.origin if spec else None
    realsense = {"devices": [], "error": None}
    try:
        import pyrealsense2 as rs
        for device in rs.context().query_devices():
            realsense["devices"].append({
                "name": device.get_info(rs.camera_info.name),
                "serial": device.get_info(rs.camera_info.serial_number),
            })
    except Exception as exc:
        realsense["error"] = f"{type(exc).__name__}: {exc}"
    calibration = []
    cache = Path.home() / ".cache/huggingface/lerobot/calibration"
    for role in ("robots/so_follower", "teleoperators/so_leader"):
        for path in sorted((cache / role).glob("*.json")):
            calibration.append({
                "path": str(path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "current_device_match_verified": False,
            })
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "command_context": "python scripts/check_real_collection.py --output <report.json>",
        "python": sys.executable,
        "scope": "Device enumeration and cached calibration inventory only",
        "devices": devices, "packages": packages, "realsense": realsense,
        "cached_calibration": calibration,
        "expected_configuration": {"leader": "SO101", "follower": "SO101",
                                   "front": "RGB camera", "wrist": "existing RGB camera",
                                   "rgbd": "RealSense D435i (separate third camera)"},
        "collection_ready": False,
        "remaining_gates": [
            "Identify distinct leader/follower ports and per-unit calibration",
            "Verify D435i RGB/depth capture, alignment, depth scale and intrinsics",
            "Identify distinct front/wrist RGB cameras and verify both captures",
            "Register all three cameras, TCP and work surface",
            "Verify guarded teleoperation and transmitted-action semantics",
            "Verify synchronized RGB/depth/state/action storage and episode readback",
        ],
        "motor_ports_opened": False, "motor_commands_sent": 0,
        "camera_streams_started": False, "new_episodes": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    # Preserve previous runs, including failure evidence.
    report = inventory()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps({"report": str(args.output), "devices": report["devices"],
                      "realsense": report["realsense"], "collection_ready": False}, indent=2))


if __name__ == "__main__":
    main()
