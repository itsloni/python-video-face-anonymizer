import cv2

video = cv2.VideoCapture("video-sample.mp4")
image = cv2.imread("cat face.jpg")
success, frame = video.read()
print(success, frame)
fps = video.get(cv2.CAP_PROP_FPS)
print(fps)

height = frame.shape[0]
width = frame.shape[1]
haar_cascade = cv2.CascadeClassifier("faces.xml")


vid_output = cv2.VideoWriter("face_anonymizer.avi", cv2.VideoWriter.fourcc(*"DIVX"), 25, (width, height))

count = 0
while success:
    faces = haar_cascade.detectMultiScale(frame, 1.1, 4)
    cv2.addWeighted(faces, 0.4, image, 0.4, 0)
    success, frame = video.read()
    count += 1
    print(success, count)
    vid_output.write(frame)

vid_output.release()
