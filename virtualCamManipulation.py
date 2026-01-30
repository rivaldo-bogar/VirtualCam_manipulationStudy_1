import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import pyvirtualcam
import os
import sys
import random

# ===============================
# MODEL PATH
# ===============================
BASE_PATH = os.path.abspath(sys.path[0])
MODEL_NAME = "modelself.tflite"
MODEL_PATH = os.path.join(BASE_PATH, MODEL_NAME)

ASCII_CHARS = list(r"$@B%8&WM#*oahkbdpqwmZO0QLCJUYXzcvunxrjft/\|()1{}[]?-_+~<>i!lI;:,\"^`'. ")

# ===============================
# SEGMENTER
# ===============================
def create_segmenter():
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.ImageSegmenterOptions(
        base_options=base_options,
        output_category_mask=True
    )
    return vision.ImageSegmenter.create_from_options(options)

# ===============================
# MATRIX FLOW ASCII
# ===============================
class MatrixRain:
    def __init__(self, cols, rows):
        self.cols = cols
        self.rows = rows
        self.y_offsets = np.random.randint(0, rows, size=cols)

    def step(self):
        self.y_offsets += 1
        for i in range(self.cols):
            if self.y_offsets[i] > self.rows + random.randint(5, 20):
                self.y_offsets[i] = random.randint(-20, 0)

# ===============================
# ASCII FLOW RENDER
# ===============================
def create_ascii_flow(frame, human_mask, rain):
    h, w = frame.shape[:2]

    cols = rain.cols
    rows = rain.rows

    # background hitam total
    output = np.zeros_like(frame)

    small_mask = cv2.resize(
        human_mask.astype(np.uint8),
        (cols, rows),
        interpolation=cv2.INTER_NEAREST
    )

    cw, ch = w / cols, h / rows

    for x in range(cols):
        y = rain.y_offsets[x]

        if 0 <= y < rows and small_mask[y, x]:
            char = random.choice(ASCII_CHARS)
            px = int(x * cw)
            py = int(y * ch)

            # draw head (bright)
            cv2.putText(
                output, char,
                (px, py),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.18,
                (0, 255, 0),
                1,
                cv2.LINE_AA
            )

            # trail (lebih gelap)
            for t in range(1, 6):
                ty = y - t
                if ty >= 0 and small_mask[ty, x]:
                    cv2.putText(
                        output, random.choice(ASCII_CHARS),
                        (px, int(ty * ch)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.18,
                        (0, 120, 0),
                        1,
                        cv2.LINE_AA
                    )

    rain.step()
    return output

# ===============================
# MAIN
# ===============================
def main():
    if not os.path.exists(MODEL_PATH):
        print("❌ Model selfie segmentation tidak ditemukan")
        return

    segmenter = create_segmenter()
    cap = cv2.VideoCapture(0)

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = 24

    # matrix density
    cols = 320
    rows = int((h / w) * cols * 0.38)
    rain = MatrixRain(cols, rows)

    print(f"✅ Matrix Flow Active | {w}x{h}")

    with pyvirtualcam.Camera(width=w, height=h, fps=fps) as vcam:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(mp.ImageFormat.SRGB, rgb)
            result = segmenter.segment(mp_image)

            mask = result.category_mask.numpy_view()
            if len(mask.shape) == 3:
                mask = mask[:, :, 0]

            human_mask = mask < 0.3

            kernel = np.ones((5, 5), np.uint8)
            human_mask = cv2.morphologyEx(
                human_mask.astype(np.uint8),
                cv2.MORPH_CLOSE,
                kernel
            ).astype(bool)

            output = create_ascii_flow(frame, human_mask, rain)

            vcam.send(cv2.cvtColor(output, cv2.COLOR_BGR2RGB))
            vcam.sleep_until_next_frame()

            cv2.imshow("MATRIX ASCII BODY (Q to Quit)", output)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
