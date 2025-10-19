import time
import pyautogui

def spam_modifier_keys(repeat=15, delay=0.1):
    keys = ["ctrl", "alt"]  # common modifier keys

    for _ in range(repeat):
        for key in keys:
            pyautogui.keyDown(key)
            pyautogui.keyUp(key)
            time.sleep(delay)

if __name__ == "__main__":
    print("Starting modifier key spam in 3 seconds...")
    time.sleep(3)
    spam_modifier_keys()
    print("Spam completed.")
# Note: This script will simulate pressing modifier keys (Ctrl, Alt) in quick succession.