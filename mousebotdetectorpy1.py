import time
import pyautogui
import math
import random

# Settings
MOVEMENT_THRESHOLD = 3  # Minimum movement distance to consider
SPEED_VARIANCE_THRESHOLD = 0.005  # If speed is too constant
ANGLE_VARIANCE_THRESHOLD = 2  # If movement is too straight
CLICK_TIME_THRESHOLD = 0.05  # Too perfect click timing
IDLE_TIME_THRESHOLD = 5  # Mouse should be idle sometimes
JITTER_THRESHOLD = 1  # Small hand tremors for humans
ACCELERATION_THRESHOLD = 0.02  # Bots move with perfect acceleration

# Tracking Data
prev_x, prev_y = pyautogui.position()
prev_time = time.time()
speeds = []
angles = []
click_times = []
last_click_time = None
idle_time = 0
jitter_count = 0
acceleration_values = []

def calculate_angle(x1, y1, x2, y2):
    """Calculate movement direction angle."""
    return math.degrees(math.atan2(y2 - y1, x2 - x1))

def detect_bot():
    """Analyze collected data and detect bots."""
    if len(speeds) < 10:
        return
    
    avg_speed = sum(speeds) / len(speeds)
    speed_variance = max(speeds) - min(speeds)
    angle_variance = max(angles) - min(angles) if angles else 0
    click_variance = max(click_times) - min(click_times) if click_times else 0
    avg_acceleration = sum(acceleration_values) / len(acceleration_values) if acceleration_values else 0
    
    bot_detected = False
    
    if speed_variance < SPEED_VARIANCE_THRESHOLD:
        print("⚠️ BOT DETECTED! Constant mouse speed.")
        bot_detected = True
    if angle_variance < ANGLE_VARIANCE_THRESHOLD:
        print("⚠️ BOT DETECTED! Perfectly straight-line movement.")
        bot_detected = True
    if click_variance < CLICK_TIME_THRESHOLD and len(click_times) > 5:
        print("⚠️ BOT DETECTED! Perfect click timing.")
        bot_detected = True
    if idle_time < IDLE_TIME_THRESHOLD:
        print("⚠️ BOT DETECTED! Mouse is never idle.")
        bot_detected = True
    if jitter_count < 2:
        print("⚠️ BOT DETECTED! No human-like jitter.")
        bot_detected = True
    if avg_acceleration < ACCELERATION_THRESHOLD:
        print("⚠️ BOT DETECTED! Constant acceleration.")
        bot_detected = True
    
    if bot_detected:
        print("🚨 BOT ACTIVITY CONFIRMED!")
    
    # Reset data
    speeds.clear()
    angles.clear()
    click_times.clear()
    acceleration_values.clear()

print("Monitoring mouse activity...")
while True:
    time.sleep(0.1)
    
    # Get current mouse position
    x, y = pyautogui.position()
    current_time = time.time()
    
    # Calculate movement distance & speed
    distance = math.dist((prev_x, prev_y), (x, y))
    elapsed_time = current_time - prev_time
    speed = distance / elapsed_time if elapsed_time > 0 else 0
    acceleration = speed / elapsed_time if elapsed_time > 0 else 0
    
    if distance > MOVEMENT_THRESHOLD:
        speeds.append(speed)
        acceleration_values.append(acceleration)
        angle = calculate_angle(prev_x, prev_y, x, y)
        angles.append(angle)
    
    # Detect Jitter (Micro Movements)
    if 0 < distance < JITTER_THRESHOLD:
        jitter_count += 1
    
    prev_x, prev_y = x, y
    prev_time = current_time
    
    # Click detection
    if pyautogui.mouseDown():
        if last_click_time:
            click_times.append(current_time - last_click_time)
        last_click_time = current_time
    
    # Check for idle time
    if distance == 0:
        idle_time += 0.1
    else:
        idle_time = 0
    
    # Perform detection analysis every few seconds
    if len(speeds) >= 10:
        detect_bot()