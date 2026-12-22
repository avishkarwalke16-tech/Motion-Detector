# Live Movement Detection

Detects movement from a laptop webcam using Python and OpenCV.

## Run
    pip install -r requirements.txt
    python motion_detector.py

Press `q` to quit.

## How it works
1. Convert each frame to grayscale and blur it.
2. Subtract the previous frame.
3. Threshold the difference and find contours.
4. Draw boxes around large moving regions.
