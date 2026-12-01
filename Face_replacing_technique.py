import cv2

video = cv2.VideoCapture("video-sample.mp4")
cat_image = cv2.imread("cat face.jpg")
success, frame = video.read()
# print(success, frame)
fps = video.get(cv2.CAP_PROP_FPS)
# print(fps)

height = frame.shape[0]
width = frame.shape[1]
haar_cascade = cv2.CascadeClassifier("faces.xml")


vid_output = cv2.VideoWriter("face_anonymizer.avi", cv2.VideoWriter.fourcc(*"DIVX"), 25, (width, height))

count = 0
while success:
    faces = haar_cascade.detectMultiScale(frame, 1.1, 4)
    # print(faces)
    for (x, y, w, h) in faces:
        cat_face = cv2.resize(cat_image, (w, h))
        face_region = frame[y:y + h, x:x + w]
        overlay = cv2.addWeighted(face_region, 0, cat_face, 1, 0)
        frame[y:y + h, x:x + w] = overlay
    vid_output.write(frame)
    success, frame = video.read()
    count += 1
    print(success, count)

vid_output.release()
