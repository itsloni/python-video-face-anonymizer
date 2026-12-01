import cv2

video = cv2.VideoCapture("smile.mp4")
success, frame = video.read()
height = frame.shape[0]
width = frame.shape[1]
haar_cascade = cv2.CascadeClassifier("faces.xml")
output_vid = cv2.VideoWriter("blurred_smile.mp4", cv2.VideoWriter.fourcc(*"DIVX"), 30, (width, height))


while success:
    faces = haar_cascade.detectMultiScale(frame, 1.1, 4)

