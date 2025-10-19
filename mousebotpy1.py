import time
import random
import pyautogui

# Settings
MOVE_SPEED = 0.2  # Constant speed (Bot-like)
CLICK_INTERVAL = 0.1  # Perfect click timing (Every 100ms)
SCROLL_SPEED = 5  # Smooth scrolling
CLICK_COUNT = 10  # Number of clicks in a row
SCREEN_WIDTH, SCREEN_HEIGHT = pyautogui.size()

def move_in_straight_line():
    """ Moves the mouse in a perfectly straight line. """
    x1, y1 = 100, 100  # Start position
    x2, y2 = SCREEN_WIDTH - 100, SCREEN_HEIGHT - 100  # End position
    
    print("Moving mouse in a straight line...")
    pyautogui.moveTo(x1, y1, duration=MOVE_SPEED)
    pyautogui.moveTo(x2, y2, duration=MOVE_SPEED)
    
def click_instantly():
    """ Clicks instantly at a perfect interval. """
    print(f"Clicking {CLICK_COUNT} times rapidly...")
    for _ in range(CLICK_COUNT):
        pyautogui.click()
        time.sleep(CLICK_INTERVAL)  # Perfect timing

def smooth_scroll():
    """ Scrolls smoothly in a constant pattern. """
    print("Scrolling smoothly...")
    for _ in range(10):
        pyautogui.scroll(SCROLL_SPEED)
        time.sleep(0.1)  # Perfect intervals

def drag_smoothly():
    """ Drags the mouse smoothly in a perfect line. """
    x1, y1 = SCREEN_WIDTH // 4, SCREEN_HEIGHT // 4
    x2, y2 = SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2
    
    print("Dragging smoothly in a perfect line...")
    pyautogui.moveTo(x1, y1, duration=MOVE_SPEED)
    pyautogui.mouseDown()
    pyautogui.moveTo(x2, y2, duration=MOVE_SPEED)
    pyautogui.mouseUp()

# Run bot actions
while True:
    move_in_straight_line()
    click_instantly()
    smooth_scroll()
    drag_smoothly()
