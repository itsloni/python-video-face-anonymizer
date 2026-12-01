import cv2
from pathlib import Path
import logging

BASE_DIR = Path(__file__).resolve().parent
INPUT_VIDEO_PATH = BASE_DIR / "smile.mp4"
INPUT_HAAR_CASCADE = BASE_DIR / "faces.xml"
OUTPUT_DIR = BASE_DIR / "blurr-output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_VIDEO_PATH = OUTPUT_DIR / "blurred_smile.avi"
FILE_LOG = BASE_DIR / "app1.log"

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(FILE_LOG),
        logging.StreamHandler()
    ]
)

def main():
    logging.info("starting Anonymizer.....")
    if INPUT_VIDEO_PATH.is_file():
        video = cv2.VideoCapture(INPUT_VIDEO_PATH)
        success, frame = video.read()
        fps = video.get(cv2.CAP_PROP_FPS)
        if not success or frame is None:
            logging.error("Failed to read input video. Check that the files are not corrupted.")
            return
        height = frame.shape[0]
        width = frame.shape[1]
        if INPUT_HAAR_CASCADE.is_file():
            haar_cascade = cv2.CascadeClassifier(INPUT_HAAR_CASCADE)
            output_vid = cv2.VideoWriter(OUTPUT_VIDEO_PATH, cv2.VideoWriter.fourcc(*"DIVX"), fps, (width, height))
            face_blurr(success, haar_cascade, frame, output_vid, video)
        else:
            logging.info("Your Haar cascade file doesn't exist or is not a file")
    else:
        logging.error("Your video does not exist or is not a file")


def face_blurr(success, haar_cascade, frame, output_vid, video):
    logging.info("face detection for blurr application has begun.......")
    count = 0
    while success:
        faces = haar_cascade.detectMultiScale(frame, 1.1, 4)
        for (x, y, w, h) in faces:
            frame[y:y+h, x:x+w] = cv2.blur(frame[y:y+h, x:x+w], (50, 50)) # The 50 is the intensity of the blur the
            # higher it is, the higher the blur.
        output_vid.write(frame)
        count += 1
        logging.info(f"Frame state: {success}, {count}")
        success, frame = video.read()

    output_vid.release()


if __name__ == "__main__":
    main()
