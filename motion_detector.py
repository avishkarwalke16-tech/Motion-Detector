"""Live movement detection using a laptop webcam. Press q to quit."""
import cv2

CAMERA_INDEX = 0   # try 1 or 2 if the wrong camera opens
MIN_AREA = 1500    # ignore moving regions smaller than this (pixels)
THRESHOLD = 25     # lower = more sensitive


def detect_motion(previous, current):
    """Return bounding boxes of regions that changed between two gray frames."""
    diff = cv2.absdiff(previous, current)
    mask = cv2.threshold(diff, THRESHOLD, 255, cv2.THRESH_BINARY)[1]
    mask = cv2.dilate(mask, None, iterations=3)  # fill small gaps
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    return [cv2.boundingRect(c) for c in contours
            if cv2.contourArea(c) >= MIN_AREA]


def preprocess(frame):
    """Grayscale and blur to reduce camera noise."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (21, 21), 0)


def main():
    camera = cv2.VideoCapture(CAMERA_INDEX)
    if not camera.isOpened():
        raise SystemExit("Could not open the camera. Check permissions "
                         "or change CAMERA_INDEX.")

    ok, frame = camera.read()
    if not ok:
        camera.release()
        raise SystemExit("Could not read from the camera.")
    previous = preprocess(frame)

    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                break

            current = preprocess(frame)
            boxes = detect_motion(previous, current)
            previous = current

            for x, y, w, h in boxes:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            status = "Movement detected" if boxes else "No movement"
            color = (0, 0, 255) if boxes else (0, 255, 0)
            cv2.putText(frame, status, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            cv2.imshow("Motion Detector (press q to quit)", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
