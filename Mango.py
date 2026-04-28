import os

import cv2
from dotenv import load_dotenv
from roboflow import Roboflow

load_dotenv()

# --- Roboflow Configuration ---
ROBOFLOW_API_KEY = os.getenv("ROBOFLOW_API_KEY", "")
ROBOFLOW_WORKSPACE_ID = "mango"
ROBOFLOW_PROJECT_ID = "mango-leaf-classification-9woxj"
ROBOFLOW_MODEL_VERSION = 8

# --- DroidCam Configuration ---
IP_WEBCAM_URL = os.getenv("IP_WEBCAM_URL", "http://192.168.43.117:4747/video")

# --- Classifier Settings ---
CONFIDENCE_THRESHOLD = 0.6
RESIZE_WIDTH = 640
RESIZE_HEIGHT = 640

# --- Mapping: English mango names to Malay names ---
MALAY_NAME_MAP = {
    "Alphonso": "Mangga Alphonso",
    "Langra": "Mangga Langra",
    "Langra 13_1": "Mangga Langra",
    "Chausa": "Mangga Chausa",
    "Chausa Desi": "Mangga Chausa",
    "Pusa Pratibha": "Mangga Pusa Pratibha",
    "Dasheri": "Mangga Dasheri",
    "Himsagar": "Mangga Himsagar",
    "Neelum": "Mangga Neelum",
    "Totapuri": "Mangga Totapuri",
    "Banganapalli": "Mangga Banganapalli",
    "Kesar": "Mangga Kesar",
    "Amrapali": "Mangga Amrapali",
    "Suvernarekha": "Mangga Suvernarekha",
    "Mallika": "Mangga Mallika",
    "Imam Pasand": "Mangga Imam Pasand",
    "Benishan": "Mangga Benishan",
    "Safeda": "Mangga Safeda",
    "Fazli": "Mangga Fazli",
    "Gulab Khas": "Mangga Gulab Khas",
    "Raspuri": "Mangga Raspuri",
    "Mulgoba": "Mangga Mulgoba",
    "Palmer": "Mangga Palmer",
    "Sindhri": "Mangga Sindhri",
    "Zardalu": "Mangga Zardalu",
    "Malda": "Mangga Malda",
    "Rumani": "Mangga Rumani",
    "Ratnagiri": "Mangga Ratnagiri",
    "Langda": "Mangga Langda",
    "Badami": "Mangga Badami",
    "Hapus": "Mangga Hapus",
    "Manila": "Mangga Manila",
}

# --- Global flag for mouse click ---
capture_flag = False

# --- Mouse callback function ---
def mouse_callback(event, x, y, flags, param):
    global capture_flag
    if event == cv2.EVENT_MBUTTONDOWN:
        print("🖱️ Middle mouse clicked – capturing frame")
        capture_flag = True


def main():
    global capture_flag

    if not ROBOFLOW_API_KEY:
        print("❌ ROBOFLOW_API_KEY not set. Add it to your .env file.")
        return

    try:
        rf = Roboflow(api_key=ROBOFLOW_API_KEY)
        project = rf.workspace(ROBOFLOW_WORKSPACE_ID).project(ROBOFLOW_PROJECT_ID)
        model = project.version(ROBOFLOW_MODEL_VERSION).model
    except Exception as e:
        print(f"❌ Failed to initialize Roboflow: {e}")
        return

    print("Connecting to DroidCam stream...")
    cap = cv2.VideoCapture(IP_WEBCAM_URL)

    if not cap.isOpened():
        print(f"❌ Cannot open video stream at {IP_WEBCAM_URL}")
        print("   Make sure DroidCam is running and the IP address is correct.")
        return

    print("✅ Connected to DroidCam!")
    print("   - Click [Middle Mouse Button] to classify")
    print("   - Press [Q] to quit\n")

    label_text = "Klik tetikus tengah untuk klasifikasi"
    confidence_text = ""

    # Set mouse callback
    cv2.namedWindow('Klasifikasi Daun Mangga')
    cv2.setMouseCallback('Klasifikasi Daun Mangga', mouse_callback)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("⚠️ Lost connection to camera stream.")
            break

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

        if capture_flag:
            capture_flag = False
            print("📸 Capturing and resizing image...")
            resized_frame = cv2.resize(frame, (RESIZE_WIDTH, RESIZE_HEIGHT))
            cv2.imwrite("capture.jpg", resized_frame)

            try:
                prediction = model.predict("capture.jpg").json()
                print("📦 Full prediction JSON:", prediction)

                outer_preds = prediction.get('predictions', [])
                if outer_preds:
                    inner_preds = outer_preds[0].get('predictions', [])
                    if inner_preds:
                        top_pred = inner_preds[0]
                        original_label = top_pred.get('class', 'Unknown')
                        label = MALAY_NAME_MAP.get(original_label, original_label)
                        confidence = top_pred.get('confidence', 0.0)

                        if confidence >= CONFIDENCE_THRESHOLD:
                            label_text = f"Jenis: {label}"
                            confidence_text = f"Keyakinan: {confidence:.2f}"
                            print(f"✅ Keputusan: {label} ({confidence:.2f})")
                        else:
                            label_text = "Keputusan kurang yakin"
                            confidence_text = f"Keyakinan: {confidence:.2f}"
                            print(f"⚠️ Keyakinan rendah: {label} ({confidence:.2f})")
                    else:
                        label_text = "Tiada ramalan dijumpai"
                        confidence_text = ""
                        print("⚠️ No inner predictions found.")
                else:
                    label_text = "Tiada ramalan dari model"
                    confidence_text = ""
                    print("⚠️ No outer predictions returned.")

            except Exception as e:
                label_text = "Ramalan gagal"
                confidence_text = ""
                print(f"❌ Error during prediction: {e}")

        # Overlay prediction info
        cv2.rectangle(frame, (5, 5), (500, 80), (255, 255, 255), -1)
        cv2.putText(frame, label_text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
        cv2.putText(frame, confidence_text, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

        cv2.imshow('Klasifikasi Daun Mangga', frame)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
