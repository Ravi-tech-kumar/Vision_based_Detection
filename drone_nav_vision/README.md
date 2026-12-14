# DroneNav-Vision: Vision-Based Obstacle Avoidance & Autonomous Navigation

A lightweight Python simulation and real-time computer vision navigation system built for a 5-member team on standard laptops (no physical drone hardware required).

## Quick Start

1. **Create a Virtual Environment & Install Dependencies:**
   ```bash
   python -m venv venv
   source venv/bin/activate      # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Run the Application:**
   ```bash
   python main.py
   ```

3. **Run Unit Tests (Verify A* Dynamic Re-routing & Grid Math):**
   ```bash
   python -m unittest discover -s tests
   ```

## Controls & Interactive Dashboard Guide

* **Left-Click on 2D Map (Right Panel):**
  * First click places the **Green Start Pin** (or moves the drone start).
  * Second click places the **Red Destination Pin** and computes the initial **A*** path.
* **Buttons / Keyboard Shortcuts:**
  * `SPACE` / **Spawn Obstacle**: Drops a new obstacle directly ahead of the flying drone to test **real-time mid-flight dynamic re-routing**.
  * `V` / **Virtual World**: Switches sensor input to the 3D simulated drone camera.
  * `C` / **Real-World Camera**: Switches sensor input to your laptop webcam (`0`) or smartphone IP camera stream.
  * `M` / **Manual Override**: Toggles manual flight (`W/A/S/D` to move, `Q/E` to rotate yaw) vs. Autonomous A* Navigation.
  * `R` / **Reset**: Clears dynamic obstacles and resets the mission.
  * `ESC` / **Emergency Stop**: Immediately halts drone velocity in a safe hover.

## Using a Smartphone as a Handheld Drone Camera
1. Install **IP Webcam** (Android) or **DroidCam** (iOS/Android) on your phone.
2. Start the video server over the same Wi-Fi network as your laptop.
3. Update `camera.phone_stream_url` in `config/settings.yaml` (e.g., `http://192.168.1.45:8080/video`) and press `C` in the dashboard.

## 5-Member Team Ownership Map
* **Member 1 (`core/simulation/`):** 3D arena physics, obstacle spawner, and quadcopter PID flight controller.
* **Member 2 (`core/sensors/`, `core/perception/`):** Threaded webcam/phone capture, Depth Anything V2 heatmaps, and sector proximity detection.
* **Member 3 (`core/mapping/`):** 4-corner metric calibration and 2D Occupancy Grid with propeller safety inflation.
* **Member 4 (`core/planning/`):** A* pathfinding and the real-time mid-flight dynamic re-routing watchdog.
* **Member 5 (`ui/`, `main.py`):** Split-screen Pygame dashboard, clickable map widget, and telemetry HUD.
