import cv2
import numpy as np
import pyautogui
from cvzone.HandTrackingModule import HandDetector
import time
from collections import deque
import math

pyautogui.FAILSAFE = False
SCREEN_W, SCREEN_H = pyautogui.size()

# Camera setup
cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)
detector = HandDetector(detectionCon=0.85, maxHands=2)

# Keyboard layout (added Space and Enter in a new row)
keyboard_keys = [
    ['Q', 'W', 'E', 'R', 'T', 'Y', 'U', 'I', 'O', 'P'],
    ['A', 'S', 'D', 'F', 'G', 'H', 'J', 'K', 'L'],
    ['Z', 'X', 'C', 'V', 'B', 'N', 'M'],
    ['Space', 'Enter']  # new row with larger keys
]

key_size = 80
spacing = 10
offset_x, offset_y = 70, 160
press_delay = 0.3
last_press_time = 0
last_key = None

# store computed key positions for hit testing
key_positions = []

# Mouse smoothing & stabilization variables
MA_WINDOW = 5             # moving average window (increase for heavier smoothing)
ma_x = deque(maxlen=MA_WINDOW)
ma_y = deque(maxlen=MA_WINDOW)

EXP_SMOOTH = 8.0          # exponential smoothing factor (larger -> smoother/slower)
prev_x, prev_y = 0.0, 0.0

MIN_MOVE_THRESHOLD = 2.0  # minimal pixel change before moving OS cursor

def draw_keyboard(img):
    """Draws virtual keyboard layout on screen and stores key positions in key_positions."""
    global key_positions
    key_positions = []
    for row_index, row in enumerate(keyboard_keys):
        x_cursor = offset_x  # use running x cursor to allow variable key widths
        y = offset_y + row_index * (key_size + spacing)

        for col_index, key in enumerate(row):
            # determine width for special keys
            if key == 'Space':
                width = key_size * 5 + spacing * 4  # big space bar
                height = key_size
            elif key == 'Enter':
                width = key_size * 2 + spacing  # wider enter
                height = key_size
            else:
                width = key_size
                height = key_size

            x1, y1 = int(x_cursor), int(y)
            x2, y2 = int(x1 + width), int(y1 + height)

            # draw rectangle and label
            cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 0), 2)
            # center text for wide keys (approx)
            text_x = x1 + 20 if width == key_size else x1 + 10
            text_y = y1 + int(height * 0.7)
            cv2.putText(img, key, (text_x, text_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0 if width == key_size else 1.0, (255, 255, 255), 3)

            # save position for hit testing
            key_positions.append((key, x1, y1, x2, y2))

            # advance cursor (add spacing after key)
            x_cursor += width + spacing

    return img


def get_key_under_finger(x, y):
    """Returns key and box under a given fingertip position using key_positions."""
    for (key, x1, y1, x2, y2) in key_positions:
        if x1 < x < x2 and y1 < y < y2:
            return key, (x1, y1, x2, y2)
    return None, None


def smooth_and_move(raw_x, raw_y):
    """Apply moving average then exponential smoothing and move the OS cursor if movement is significant."""
    global ma_x, ma_y, prev_x, prev_y

    ma_x.append(raw_x)
    ma_y.append(raw_y)

    avg_x = sum(ma_x) / len(ma_x)
    avg_y = sum(ma_y) / len(ma_y)

    # exponential smoothing
    sm_x = prev_x + (avg_x - prev_x) / EXP_SMOOTH
    sm_y = prev_y + (avg_y - prev_y) / EXP_SMOOTH

    dist = math.hypot(sm_x - prev_x, sm_y - prev_y)
    if dist >= MIN_MOVE_THRESHOLD or (prev_x == 0 and prev_y == 0):
        px = int(sm_x)
        py = int(sm_y)
        try:
            pyautogui.moveTo(px, py)
        except Exception:
            pass
        prev_x, prev_y = sm_x, sm_y


while True:
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)
    hands, img = detector.findHands(img)
    num_hands = len(hands)

    # --- Typing Mode (Both hands) & Enter gesture ---
    if num_hands == 2:
        img = draw_keyboard(img)
        cv2.putText(img, "Typing Mode (Both Hands)", (50, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)

        # Check for BOTH-HANDS CLOSED (both fists) -> ENTER
        try:
            hand1_fingers = detector.fingersUp(hands[0])
            hand2_fingers = detector.fingersUp(hands[1])
        except Exception:
            hand1_fingers = None
            hand2_fingers = None

        if hand1_fingers == [0, 0, 0, 0, 0] and hand2_fingers == [0, 0, 0, 0, 0]:
            current_time = time.time()
            if current_time - last_press_time > press_delay:
                pyautogui.press('enter')
                last_press_time = current_time
                last_key = 'Enter'
                cv2.putText(img, "ENTER (Both Hands Closed)", (50, 150),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
            # skip normal typing for this frame
        else:
            # Normal typing logic (both hands open)
            for hand in hands:
                lmList = hand["lmList"]
                fingers = detector.fingersUp(hand)
                fingertip_ids = [4, 8, 12, 16, 20]

                if fingers == [1, 1, 1, 1, 1]:  # all open
                    for fid in fingertip_ids:
                        # guard for index
                        if fid >= len(lmList):
                            continue
                        x, y = lmList[fid][0:2]
                        cv2.circle(img, (x, y), 10, (0, 255, 255), cv2.FILLED)
                        key, box = get_key_under_finger(x, y)
                        if key:
                            x1, y1, x2, y2 = box
                            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 150, 255), 2)

                            if fid == 4:
                                base_y = lmList[2][1]
                            else:
                                base_y = lmList[fid - 2][1]
                            tip_y = lmList[fid][1]
                            diff = abs(tip_y - base_y)

                            if diff < 30:
                                current_time = time.time()
                                if (current_time - last_press_time > press_delay) or (key != last_key):
                                    # handle special keys
                                    if key == 'Space':
                                        pyautogui.press('space')
                                    elif key == 'Enter':
                                        pyautogui.press('enter')
                                    else:
                                        pyautogui.typewrite(key.lower())

                                    last_press_time = current_time
                                    last_key = key
                                    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), cv2.FILLED)
                                    # For wider keys, center text a bit differently
                                    text_x = x1 + 20 if (x2 - x1) == key_size else x1 + 10
                                    cv2.putText(img, key, (text_x, y1 + 55),
                                                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)

    # --- Mouse Mode (One hand with thumb, index, middle open) ---
    elif num_hands == 1:
        hand = hands[0]
        lmList = hand["lmList"]
        fingers = detector.fingersUp(hand)

        # thumb, index, middle open → mouse mode
        if fingers[0] == 1 and fingers[1] == 1 and fingers[2] == 1 and fingers[3] == 0 and fingers[4] == 0:
            cv2.putText(img, "Mouse Mode", (50, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 3)

            # guard for sufficient landmarks
            if len(lmList) > 8:
                x1, y1 = lmList[8][0:2]  # index tip

                # Map camera coords to screen coords (adjust mapping range if needed)
                screen_x = np.interp(x1, [100, 1180], [0, SCREEN_W])
                screen_y = np.interp(y1, [100, 680], [0, SCREEN_H])

                # apply smoothing + move
                smooth_and_move(screen_x, screen_y)

                # show small circle on camera frame at fingertip
                cv2.circle(img, (int(x1), int(y1)), 8, (255, 255, 0), cv2.FILLED)

                # --- Left Click: thumb + index ---
                try:
                    dist_left, _, _ = detector.findDistance(lmList[4][0:2], lmList[8][0:2], img)
                    if dist_left < 35:
                        pyautogui.click(button='left')
                        cv2.putText(img, "Left Click", (100, 150),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                        time.sleep(0.2)
                except Exception:
                    pass

                # --- Right Click: thumb + middle ---
                try:
                    dist_right, _, _ = detector.findDistance(lmList[4][0:2], lmList[12][0:2], img)
                    if dist_right < 35:
                        pyautogui.click(button='right')
                        cv2.putText(img, "Right Click", (100, 200),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                        time.sleep(0.2)
                except Exception:
                    pass
            else:
                cv2.putText(img, "Tracking unstable - move hand clearly into frame", (50, 150),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        else:
            # reset MA buffers to avoid stale smoothing values next time mouse mode is activated
            ma_x.clear()
            ma_y.clear()
            cv2.putText(img, "Idle (One Hand Detected)", (50, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

    else:
        cv2.putText(img, "No Hand Detected", (50, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

    cv2.imshow("Virtual Keyboard + Mouse Control", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
