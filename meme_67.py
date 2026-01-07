import cv2
import mediapipe as mp
import time
import numpy as np
from collections import deque

# -------- SETUP --------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0)

# -------- SIMPLIFIED & MORE SENSITIVE VARIABLES --------
position_buffer = deque(maxlen=8)  # Longer buffer for smoothing

# Detection parameters - MORE SENSITIVE
MOVEMENT_THRESHOLD = 12  # Lower = more sensitive
MIN_DISTANCE = 25  # Minimum movement to count
COOLDOWN = 0.2  # Faster response
SEQUENCE_TIMEOUT = 1.2  # Time window for UP-DOWN sequence

# State
prev_direction = None
last_detection_time = 0
waiting_for_down = False
waiting_since = 0

# Counter
counter_67 = 0
show_67_until = 0

# Load 67 image
img_67 = cv2.imread("67.png")
if img_67 is not None:
    img_67 = cv2.resize(img_67, (250, 250))

print("=" * 50)
print("Enhanced 67 Detector - DEBUGGING MODE")
print("=" * 50)
print("Make UP then DOWN hand motion")
print("Watch the debug info on screen")
print("Press Q to quit")
print("=" * 50)


# -------- HELPER FUNCTIONS --------
def get_smoothed_position(buffer):
    """Get average of recent positions"""
    if len(buffer) < 3:
        return None
    return sum(buffer) / len(buffer)


# -------- MAIN LOOP --------
frame_count = 0
debug_text = []

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    debug_text = []  # Clear debug info each frame
    current_y = None

    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]

        # Track wrist position
        wrist = hand_landmarks.landmark[mp_hands.HandLandmark.WRIST]
        current_y = int(wrist.y * h)

        # Add to buffer
        position_buffer.append(current_y)

        # Get smoothed position
        smoothed_y = get_smoothed_position(position_buffer)

        if smoothed_y is not None and len(position_buffer) >= 5:
            # Calculate movement from older position for better detection
            old_y = position_buffer[0]
            movement = smoothed_y - old_y

            debug_text.append(f"Movement: {movement:.1f}")
            debug_text.append(f"Threshold: {MOVEMENT_THRESHOLD}")

            # Detect direction
            current_direction = None
            if movement < -MOVEMENT_THRESHOLD:  # Moving UP (negative Y)
                current_direction = "UP"
            elif movement > MOVEMENT_THRESHOLD:  # Moving DOWN (positive Y)
                current_direction = "DOWN"

            if current_direction:
                debug_text.append(f"Direction: {current_direction}")

            now = time.time()

            # Detection logic
            if current_direction and (now - last_detection_time) > COOLDOWN:

                # Detect UP movement
                if current_direction == "UP" and prev_direction != "UP":
                    debug_text.append(">>> UP DETECTED <<<")
                    waiting_for_down = True
                    waiting_since = now
                    prev_direction = "UP"
                    last_detection_time = now

                    # Visual feedback
                    cv2.putText(frame, "UP!", (w // 2 - 80, h // 2),
                                cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 255, 255), 5)

                # Detect DOWN movement (after UP)
                elif current_direction == "DOWN" and waiting_for_down:
                    # Check if within time window
                    if (now - waiting_since) < SEQUENCE_TIMEOUT:
                        debug_text.append(">>> 67 COMPLETE! <<<")
                        counter_67 += 1
                        show_67_until = time.time() + 1.5

                        # Flash screen
                        overlay = frame.copy()
                        cv2.rectangle(overlay, (0, 0), (w, h), (0, 255, 0), -1)
                        frame = cv2.addWeighted(frame, 0.7, overlay, 0.3, 0)

                    waiting_for_down = False
                    prev_direction = "DOWN"
                    last_detection_time = now

                    # Visual feedback
                    cv2.putText(frame, "DOWN!", (w // 2 - 100, h // 2),
                                cv2.FONT_HERSHEY_SIMPLEX, 3, (255, 255, 0), 5)

            # Timeout waiting state
            if waiting_for_down and (now - waiting_since) > SEQUENCE_TIMEOUT:
                debug_text.append("(timeout - waiting reset)")
                waiting_for_down = False

            # Draw tracking visualization
            cv2.circle(frame, (w // 2, int(smoothed_y)), 15, (255, 0, 255), -1)

            # Draw movement indicator
            indicator_x = w - 100
            indicator_y_center = h // 2
            cv2.rectangle(frame, (indicator_x - 30, 50),
                          (indicator_x + 30, h - 50), (50, 50, 50), -1)

            # Draw position bar
            bar_y = int(np.interp(smoothed_y, [0, h], [50, h - 50]))
            cv2.circle(frame, (indicator_x, bar_y), 20, (0, 255, 0), -1)

            # Draw center line
            cv2.line(frame, (indicator_x - 30, indicator_y_center),
                     (indicator_x + 30, indicator_y_center), (255, 255, 255), 2)

        # Draw hand landmarks
        mp_draw.draw_landmarks(
            frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
            mp_draw.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=3),
            mp_draw.DrawingSpec(color=(255, 0, 0), thickness=2)
        )

    else:
        debug_text.append("NO HAND DETECTED")
        # Reset when hand lost
        position_buffer.clear()
        waiting_for_down = False
        prev_direction = None

    # -------- UI DISPLAY --------
    # Main counter - BIG and prominent
    cv2.rectangle(frame, (10, 10), (400, 120), (0, 0, 0), -1)
    cv2.rectangle(frame, (10, 10), (400, 120), (0, 255, 0), 3)
    cv2.putText(frame, f"67 COUNT: {counter_67}", (25, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 4)

    # State indicator
    state_text = "WAITING FOR UP"
    state_color = (100, 100, 255)
    if waiting_for_down:
        state_text = "WAITING FOR DOWN"
        state_color = (0, 255, 255)

    cv2.rectangle(frame, (10, 130), (400, 180), (0, 0, 0), -1)
    cv2.putText(frame, state_text, (20, 165),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, state_color, 2)

    # Debug info panel
    debug_y = 200
    for i, text in enumerate(debug_text):
        cv2.putText(frame, text, (10, debug_y + i * 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # Instructions
    cv2.putText(frame, "Move hand UP then DOWN", (10, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

    # -------- SHOW 67 IMAGE --------
    if img_67 is not None and time.time() < show_67_until:
        # Center with pulsing
        pulse = int(30 * abs(np.sin(time.time() * 15)))
        img_size = 250 + pulse
        img_67_resized = cv2.resize(img_67, (img_size, img_size))

        y1 = max(0, h // 2 - img_size // 2)
        y2 = min(h, y1 + img_size)
        x1 = max(0, w // 2 - img_size // 2)
        x2 = min(w, x1 + img_size)

        crop_h = y2 - y1
        crop_w = x2 - x1

        if crop_h > 0 and crop_w > 0:
            img_crop = img_67_resized[:crop_h, :crop_w]
            frame[y1:y2, x1:x2] = img_crop

        # "67!" text
        cv2.putText(frame, "67!", (w // 2 - 100, h - 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 4, (0, 255, 0), 8)

    cv2.imshow("67 Detector - Debug Mode", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print(f"\nSession complete! Total 67s detected: {counter_67}")