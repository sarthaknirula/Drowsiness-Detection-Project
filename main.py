#Step - 4 : setting up haar cascade and open-cv for eye detection and prediction 

import cv2
import numpy as np
import time 
import math
import os
from keras.models import load_model
from keras.applications.mobilenet_v2 import preprocess_input

#trained model
MODEL_PATH = r'E:\python\Drowsiness Detection Project\prasadvpatil\mrl-dataset\models\eye_state_mobilenetv2_finetuned.h5'
#alarm sound
ALARM_PATH = r'E:\python\Drowsiness Detection Project\assets\mixkit-alarm-clock-beep-988.wav'

FRAME_WIDTH  = 640 # generally webcam frames can be large (like 1280*720) so instead of processing a larger frame
# we reduce its width to process it faster , it automatically determined frame's height given the width.

MIN_FACE_SIZE = 80 #no need to consider faces below this size as it will be difficult to detect eyes(reliably).

MAX_CLOSED_FRAMES = 25 #if eyes are closed for more than 25 frames - then result is drowsy.

MATCH_SIZE = 200 #if the person's next position is within 80 frames of old position then it is the same person.

EYE_TARGET = (224,224) # eye-captures should be reframed to this size to give to the model.

##### pipeline 

# loading model
if not os.path.exists(MODEL_PATH) :
    raise FileNotFoundError("'Either the path is wrong or the file don't exist.")

model = load_model(MODEL_PATH)
print(f"Loaded Model : {MODEL_PATH}")

# loading haar cascade classifiers
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml") #face_classifier
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml") #eye_classifier

# alarm_function

def playAlarm(alarm_path) :
    from playsound import playsound
    playsound(alarm_path,block=False)

#centroid calculation
def calculateCentroid(bounding_box_of_face):
    x,y,w,h = bounding_box_of_face
    return (int(x+w/2) , int(y+h/2))

def match_faces(detected_bboxes, people, max_dist=MATCH_SIZE):
    """Matches new detected face boxes with existing tracked persons."""

    matches = []
    assigned = set()
    detected_centroids = [calculateCentroid(b) for b in detected_bboxes]

    for i, bbox in enumerate(detected_bboxes):
        cx, cy = detected_centroids[i]
        best_id = None
        best_dist = None

        for pid, info in people.items():
            px, py = info['centroid']
            dist = math.sqrt((cx - px)**2 + (cy - py)**2)

            if dist < max_dist and (best_dist is None or dist < best_dist) and pid not in assigned:
                best_dist = dist
                best_id = pid   

        matches.append((best_id, bbox))
        if best_id is not None:
            assigned.add(best_id)

    return matches


people = {} # hold person_id and info
next_person_id = 0 # increments when new person detected.

#webcam capturing now
cap = cv2.VideoCapture(1)
time.sleep(0.3)
prev_time = time.time() # to calculate FPS

try : 
    cv2.namedWindow("Detector", cv2.WINDOW_NORMAL)
    while True : 
        ret,frame = cap.read()
        if not ret :
            break

        h0,w0 = frame.shape[:2]
        #resizing frame for faster computation
        if w0 > FRAME_WIDTH :
            scale = FRAME_WIDTH/float(w0) #how much frame to shrink
            frame = cv2.resize(frame, (FRAME_WIDTH, int(h0 * scale)))

        gray_image = cv2.cvtColor(frame , cv2.COLOR_BGR2GRAY)

        #face detection 
        faces = face_cascade.detectMultiScale(frame , scaleFactor=1.1 , minNeighbors=5 , minSize=(MIN_FACE_SIZE,MIN_FACE_SIZE))
        faces = sorted(faces,key= lambda b : b[2]*b[3] , reverse=True)

        # matching faces now 
        matches = match_faces(list(faces),people)

        seen_ids = set()

        for matched_id , bbox in matches :
            x,y,w,h = bbox
            cx,cy = calculateCentroid(bbox)

            if matched_id is None :
                #new person
                pid = next_person_id
                next_person_id+=1
                people[pid] = {
                    'bbox' : bbox,
                    'centroid' : (cx,cy),
                    'closed_frames' : 0,
                    'blink_count': 0,
                    'last_state': 'open',
                    'last_seen': time.time()
                }
            else : 
                # Existing person
                pid = matched_id
                people[pid]['bbox'] = bbox
                people[pid]['centroid'] = (cx, cy)
                people[pid]['last_seen'] = time.time()

            seen_ids.add(pid)

            #cropping face region
            fx,fy,fh,fw = bbox
            face_color = frame[fy:fy + fh, fx:fx + fw]
            face_gray = gray_image[fy:fy + fh, fx:fx + fw]

            # Detect eyes inside face
            eyes = eye_cascade.detectMultiScale(face_gray)
            eyes = sorted(eyes, key=lambda e: e[2] * e[3], reverse=True)[:2]

            # For each eye detected in the face
            eye_states = []
            for (ex, ey, ew, eh) in eyes:
                pad = 2
                sx = max(0, ex-pad); sy = max(0, ey-pad)
                ex2 = min(fw, ex+ew+pad); ey2 = min(fh, ey+eh+pad)
                eye_img = face_color[sy:ey2, sx:ex2]
                if eye_img.size == 0:
                    continue
                eye_rgb = cv2.cvtColor(eye_img, cv2.COLOR_BGR2RGB)
                eye_resized = cv2.resize(eye_rgb, EYE_TARGET)
                inp = preprocess_input(np.expand_dims(eye_resized.astype(np.float32), axis=0))
                pred = model.predict(inp, verbose=0)[0][0]
                state = 'open' if pred > 0.5 else 'closed'
                eye_states.append(state)
                col = (0,255,0) if state=='open' else (0,0,255)
                cv2.rectangle(face_color, (sx,sy), (ex2,ey2), col, 1)

                # Aggregate eye_states into face state
                if len(eye_states) == 0:
                    current_state = people[pid]['last_state']
                else:
                    current_state = 'open' if eye_states.count('open') >= eye_states.count('closed') else 'closed'

                # Update counters
                if current_state == 'closed':
                    people[pid]['closed_frames'] += 1
                else:
                    if people[pid]['closed_frames'] > 1:
                        people[pid]['blink_count'] += 1
                    people[pid]['closed_frames'] = 0
                people[pid]['last_state'] = current_state

                # Draw and alert
                label = f"ID:{pid} {current_state} Blinks:{people[pid]['blink_count']}"
                cv2.rectangle(frame, (fx,fy), (fx+fw, fy+fh), (255,200,0), 2)
                cv2.putText(frame, label, (fx, fy-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,200,0), 1)
                if people[pid]['closed_frames'] > MAX_CLOSED_FRAMES:
                    cv2.putText(frame, f"DROWSY!", (fx, fy+fh+25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
                    if os.path.exists(ALARM_PATH):
                        playAlarm(ALARM_PATH)


##### Step - 5 : Cleanup (Remove people not seen for 2 seconds and More)

                # Remove people not seen for some time (cleanup)
                now = time.time()
                remove = []
                for pid, info in list(people.items()):
                    if pid not in seen_ids and (now - info['last_seen'] > 2.0):
                        remove.append(pid)
                for r in remove:
                    del people[r]

                # FPS display
                curr_time = time.time()
                fps = 1.0 / (curr_time - prev_time + 1e-8)
                prev_time = curr_time
                cv2.putText(frame, f"FPS: {fps:.1f}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 1)

                cv2.imshow("Drowsiness Detector", frame)
            
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

finally:
    cap.release()
    cv2.destroyAllWindows()





