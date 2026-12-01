import cv2

video = cv2.VideoCapture("smile.mp4")
success, frame = video.read()
height = frame.shape[0]
width = frame.shape[1]
haar_cascade = cv2.CascadeClassifier("faces.xml")
output_vid = cv2.VideoWriter("blurred_smile.avi", cv2.VideoWriter.fourcc(*"DIVX"), 30, (width, height))

count = 0
while success:
    faces = haar_cascade.detectMultiScale(frame, 1.1, 4)
    for (x, y, w, h) in faces:
        frame[y:y+h, x:x+w] = cv2.blur(frame[y:y+h, x:x+w], (50, 50)) # The 50 is the intensity of the blur the higher, the higher the
        # blur the lower the number the lower the blur and the more the face is obvious.
    output_vid.write(frame)
    count += 1
    print(count)
    success, frame = video.read()


output_vid.release()
