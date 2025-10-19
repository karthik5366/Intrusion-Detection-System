from pynput import keyboard
import time
import statistics

# Settings
THRESHOLD_CPM = 1000  # Flag if CPM is above this
THRESHOLD_HOLD_TIME = 0.5  # Flag key holding only if spam-like behavior is detected
THRESHOLD_REPEATED_KEYS = 15  # Flag if a single key is repeated more than 15 times in a row
THRESHOLD_CONSTANT_INTERVAL = 0.005  # If variance in keystroke intervals is too low
THRESHOLD_SUSPICIOUS_CPM = 500  # Even bots with lower speed can be detected
THRESHOLD_LOW_BACKSPACE = 3  # If user types a lot but rarely presses backspace

keystrokes = []
press_times = {}  # Stores key press timestamps
backspace_count = 0
start_time = None
last_key = None
repeated_key_count = 0  # Track how many times the same key is pressed consecutively

def on_press(key):
    global start_time, keystrokes, backspace_count, last_key, repeated_key_count

    if start_time is None:
        start_time = time.time()  # Start timing on first key press

    # Log key press time
    press_times[key] = time.time()

    # Detect Backspace Usage
    if key == keyboard.Key.backspace:
        backspace_count += 1

    # Detect repeated key patterns
    if key == last_key:
        repeated_key_count += 1
    else:
        repeated_key_count = 1  # Reset count when a different key is pressed

    last_key = key  # Store last pressed key

    # Log keystroke time
    keystrokes.append(time.time())

    if len(keystrokes) >= 10:  # Analyze behavior after 10 keystrokes
        analyze_typing_behavior()

def on_release(key):
    global press_times

    if key in press_times:
        hold_time = time.time() - press_times[key]
        if hold_time > THRESHOLD_HOLD_TIME and repeated_key_count > 10:
            print(f"⚠️ Holding Detected: {key} was held for {hold_time:.2f}s (Potential Spam)")

    if key == keyboard.Key.esc:  # Stop when ESC is pressed
        return False

def analyze_typing_behavior():
    global keystrokes, start_time, backspace_count, repeated_key_count

    elapsed_time = time.time() - start_time
    cpm = (len(keystrokes) / elapsed_time) * 60  # Characters Per Minute

    # Measure keystroke intervals
    intervals = [keystrokes[i] - keystrokes[i - 1] for i in range(1, len(keystrokes))]
    avg_interval = sum(intervals) / len(intervals) if intervals else 0
    interval_variance = statistics.variance(intervals) if len(intervals) > 1 else 0

    # Print typing analysis
    print(f"Speed: {int(cpm)} CPM, Avg Interval: {avg_interval:.3f}s, Interval Variance: {interval_variance:.6f}, Backspaces: {backspace_count}, Repeated Keys: {repeated_key_count}")

    # Bot Detection Logic
    if cpm > THRESHOLD_CPM and avg_interval < 0.05:
        print("⚠️ BOT DETECTED! Unrealistic typing speed & consistent key presses.")

    # Detect excessive key holding (only if spam-like)
    if repeated_key_count > THRESHOLD_REPEATED_KEYS:
        print("⚠️ BOT DETECTED! Possible key spam detected.")

    # Detect bots with constant interval variance
    if cpm > THRESHOLD_SUSPICIOUS_CPM and interval_variance < THRESHOLD_CONSTANT_INTERVAL:
        print("⚠️ BOT DETECTED! Typing intervals are unnaturally consistent.")

    # Detect suspiciously low backspace usage
    if cpm > THRESHOLD_SUSPICIOUS_CPM and backspace_count < THRESHOLD_LOW_BACKSPACE:
        print("⚠️ BOT DETECTED! High typing speed with almost no mistakes.")

# Listen for keystrokes
with keyboard.Listener(on_press=on_press, on_release=on_release) as listener:
    listener.join()
