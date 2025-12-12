from flask import Flask, render_template, request, url_for, Response
import cv2, os, time
import numpy as np
from ultralytics import YOLO
import requests
import json

#import serial

model = YOLO("yolov8n-pose.pt")

app = Flask(__name__)
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

camera_running = False
FALL_CONF_THRESHOLD = 0.5


SKELETON = [
    (5, 7), (7, 9), (6, 8), (8, 10),  # arms
    (11, 13), (13, 15), (12, 14), (14, 16),  # legs
    (5, 6), (11, 12),  # shoulders, hips
    (5, 11), (6, 12)   # torso
]


def is_fallen(kpts):
    try:
        left_shoulder = kpts[5][:2]
        right_shoulder = kpts[6][:2]
        left_hip = kpts[11][:2]
        right_hip = kpts[12][:2]

        if kpts[5][2] < FALL_CONF_THRESHOLD or kpts[6][2] < FALL_CONF_THRESHOLD:
            return False
        if kpts[11][2] < FALL_CONF_THRESHOLD or kpts[12][2] < FALL_CONF_THRESHOLD:
            return False

        vertical_dist = abs((left_shoulder[1] + right_shoulder[1]) / 2 -
                            (left_hip[1] + right_hip[1]) / 2)
        horizontal_dist = abs((left_shoulder[0] + right_shoulder[0]) / 2 -
                              (left_hip[0] + right_hip[0]) / 2)

        return horizontal_dist > vertical_dist
    except:
        return False


def process_video(input_path, output_path, width=640, height=360):
    cap = cv2.VideoCapture(input_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS))

    fourcc = cv2.VideoWriter_fourcc(*'avc1')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (width, height))
        results = model(frame, verbose=False)

        for r in results:
            if r.keypoints is None:
                continue

            boxes = r.boxes.xyxy.cpu().numpy()
            kpts = r.keypoints.xy.cpu().numpy()
            kpts_conf = r.keypoints.conf.cpu().numpy()

            for person_id in range(len(kpts)):
                person_kpts = np.hstack((kpts[person_id], kpts_conf[person_id][:, None]))
                x1, y1, x2, y2 = boxes[person_id].astype(int)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                for (x, y, conf) in person_kpts:
                    if conf > FALL_CONF_THRESHOLD:
                        cv2.circle(frame, (int(x), int(y)), 4, (0, 0, 255), -1)

                for (p1, p2) in SKELETON:
                    if person_kpts[p1][2] > FALL_CONF_THRESHOLD and person_kpts[p2][2] > FALL_CONF_THRESHOLD:
                        pt1 = (int(person_kpts[p1][0]), int(person_kpts[p1][1]))
                        pt2 = (int(person_kpts[p2][0]), int(person_kpts[p2][1]))
                        cv2.line(frame, pt1, pt2, (255, 0, 0), 2)

                if is_fallen(person_kpts):
                    cv2.putText(frame, "FALL DETECTED!", (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        out.write(frame)

    cap.release()
    out.release()


def gen_camera():
    global camera_running
    cap = cv2.VideoCapture(0)

    while camera_running:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, verbose=False)

        for r in results:
            if r.keypoints is None:
                continue

            boxes = r.boxes.xyxy.cpu().numpy()
            kpts = r.keypoints.xy.cpu().numpy()
            kpts_conf = r.keypoints.conf.cpu().numpy()

            for person_id in range(len(kpts)):
                person_kpts = np.hstack((kpts[person_id], kpts_conf[person_id][:, None]))
                x1, y1, x2, y2 = boxes[person_id].astype(int)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                for (x, y, conf) in person_kpts:
                    if conf > FALL_CONF_THRESHOLD:
                        cv2.circle(frame, (int(x), int(y)), 4, (0, 0, 255), -1)

                for (p1, p2) in SKELETON:
                    if person_kpts[p1][2] > FALL_CONF_THRESHOLD and person_kpts[p2][2] > FALL_CONF_THRESHOLD:
                        pt1 = (int(person_kpts[p1][0]), int(person_kpts[p1][1]))
                        pt2 = (int(person_kpts[p2][0]), int(person_kpts[p2][1]))
                        cv2.line(frame, pt1, pt2, (255, 0, 0), 2)

                if is_fallen(person_kpts):
                    cv2.putText(frame, "FALL DETECTED!", (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
##                    SerialObj = serial.Serial('COM3')
##                    SerialObj.baudrate = 9600
##                    SerialObj.bytesize = 8
##                    SerialObj.parity   ='N'
##                    SerialObj.stopbits = 1
##                    its = f"{data}".encode()
##                    SerialObj.write(its)
##                    print('data moved')
##                    SerialObj.close()

        _, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

    cap.release()

def gen_camera():
    global camera_running
    cap = cv2.VideoCapture(0)
    os.makedirs("static/detected", exist_ok=True)  # Ensure folder exists

    while camera_running:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, verbose=False)

        for r in results:
            if r.keypoints is None:
                continue

            boxes = r.boxes.xyxy.cpu().numpy()
            kpts = r.keypoints.xy.cpu().numpy()
            kpts_conf = r.keypoints.conf.cpu().numpy()

            for person_id in range(len(kpts)):
                person_kpts = np.hstack((kpts[person_id], kpts_conf[person_id][:, None]))
                x1, y1, x2, y2 = boxes[person_id].astype(int)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                for (x, y, conf) in person_kpts:
                    if conf > FALL_CONF_THRESHOLD:
                        cv2.circle(frame, (int(x), int(y)), 4, (0, 0, 255), -1)

                for (p1, p2) in SKELETON:
                    if person_kpts[p1][2] > FALL_CONF_THRESHOLD and person_kpts[p2][2] > FALL_CONF_THRESHOLD:
                        pt1 = (int(person_kpts[p1][0]), int(person_kpts[p1][1]))
                        pt2 = (int(person_kpts[p2][0]), int(person_kpts[p2][1]))
                        cv2.line(frame, pt1, pt2, (255, 0, 0), 2)

                if is_fallen(person_kpts):
                    cv2.putText(frame, "FALL DETECTED!", (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    
                    # Save snapshot
                    timestamp = int(time.time())
                    snap_path = f"static/detected/fall_{timestamp}.jpg"
                    cv2.imwrite(snap_path, frame)

##SerialObj = serial.Serial('COM3')
##                    SerialObj.baudrate = 9600
##                    SerialObj.bytesize = 8
##                    SerialObj.parity   ='N'
##                    SerialObj.stopbits = 1
##                    its = f"{data}".encode()
##                    SerialObj.write(its)
##                    print('data moved')
##                    SerialObj.close()

        _, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

    cap.release()

@app.route("/")
def dashboard():
    return render_template("dashboard.html")


@app.route("/upload", methods=["GET", "POST"])
def upload():
    video_url = None
    message = ""
    if request.method == "POST":
        file = request.files["video"]
        if file:
            filename = str(int(time.time())) + ".mp4"
            filepath = os.path.join(UPLOAD_FOLDER, filename)
            file.save(filepath)

            output_name = "processed_" + filename
            output_path = os.path.join(UPLOAD_FOLDER, output_name)
            t1 = time.time()
            process_video(filepath, output_path)
            print('Processing completed in',time.time()-t1,'sec')
            video_url = url_for("static", filename=f"uploads/{output_name}")
            message = "Video processed successfully!"
            
    return render_template("upload.html", video_url=video_url, message=message)


@app.route("/camera")
def camera_page():
    return render_template("camera.html")


@app.route("/camera_feed")
def camera_feed():
    return Response(gen_camera(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/start_camera")
def start_camera():
    global camera_running
    camera_running = True
    return "Camera Started"


@app.route("/stop_camera")
def stop_camera():
    global camera_running
    camera_running = False
    return "Camera Stopped"



@app.route("/reports", methods=["GET","POST"])
def reports():
    url = "http://iotbegineer.com/api/sensors"

    headers = {'username': 'iotbegin004', 'Content-Type': 'application/json'}
    response = requests.get(url, headers=headers)
    response_data = response.json()
    #print(response_data)
    
    if response_data.get("status")  == "success":
        data = response_data["data"][0]
        results = []
        for d in response_data["data"]:
            sensor_data = {
                "sensor1": d.get("sensor1"),
                "sensor2": d.get("sensor2"),
                "sensor3": d.get("created_at")
            }
            results.append(sensor_data)
        print(results)

        return render_template("report.html", results=results)

    
    else:
        return jsonify({"error": "Failed to fetch data"})
    #return render_template("report.html", results=results)


if __name__ == "__main__":
    app.run(debug=False)


