import cv2
import logging
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
INPUT_VIDEO_PATH = BASE_DIR / "video-sample.mp4"
INPUT_IMAGE_PATH = BASE_DIR / "cat face.jpg"
INPUT_HAAR_CASCADE = BASE_DIR / "faces.xml"
OUTPUT_DIR = BASE_DIR / "output_video"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_VIDEO_PATH = OUTPUT_DIR / "face_anonymizer.avi"
FILE_LOG = BASE_DIR / "app.log"


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(FILE_LOG),
        logging.StreamHandler()
    ]
)

def main():
    logging.info("Anonymizer started ......")
    if INPUT_VIDEO_PATH.is_file() and INPUT_IMAGE_PATH.is_file():
        video = cv2.VideoCapture(INPUT_VIDEO_PATH)
        success, frame = video.read()
        cat_image = cv2.imread(INPUT_IMAGE_PATH)
        if not success or frame is None or cat_image is None:
            logging.error("Failed to read video or cat image. Check that the files are not corrupted.")
            return
        height = frame.shape[0]
        width = frame.shape[1]
        fps = video.get(cv2.CAP_PROP_FPS)

        if INPUT_HAAR_CASCADE.is_file():
            haar_cascade = cv2.CascadeClassifier(INPUT_HAAR_CASCADE)
            vid_output = cv2.VideoWriter(OUTPUT_VIDEO_PATH, cv2.VideoWriter.fourcc(*"DIVX"), fps, (width, height))
            face_replacing_technique(video, vid_output, haar_cascade, success, frame, cat_image)
            logging.info("Anonymizer completed.")
        else:
            logging.error("Haar cascade is not a file or does not exist")
    else:
        logging.error("Video and/or file does not exist. Please check your directory")


def face_replacing_technique(video, vid_output, haar_cascade, success, frame, cat_image):
    logging.info("face replacing technique started to take place ......")
    count = 0
    while success:
        faces = haar_cascade.detectMultiScale(frame, 1.1, 4)
        for (x, y, w, h) in faces:
            cat_face = cv2.resize(cat_image, (w, h))
            face_region = frame[y:y + h, x:x + w]
            overlay = cv2.addWeighted(face_region, 0, cat_face, 1, 0)
            frame[y:y + h, x:x + w] = overlay
        vid_output.write(frame)
        success, frame = video.read()
        count += 1
        logging.info(f"Frame state:{success},{count}")
    vid_output.release()



if __name__ == "__main__":
    main()
