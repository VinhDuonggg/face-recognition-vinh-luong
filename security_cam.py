import cv2
import numpy as np
import tensorflow as tf
import requests
import time
import os

# ==========================================
# 1. CẤU HÌNH THÔNG SỐ
# ==========================================
MODEL_PATH = "model.tflite"  
# Đã sửa lại biến Token để hàm bên dưới gọi chính xác
TELEGRAM_TOKEN = "7953008949:AAHv87tOpcK39efCG0DnkQO4iD1bo7imffs" 
CHAT_ID = "-5132955152" 

# Thứ tự Alphabet: 0 là Duong Quang Vinh, 1 là Luongxitin
LABELS = ["Duong Quang Vinh", "Luongxitin"] 

# ==========================================
# 2. KHỞI TẠO HỆ THỐNG
# ==========================================
try:
    interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    print("--- Đã tải mô hình AI thành công ---")
except Exception as e:
    print(f"Lỗi tải mô hình: {e}. Hãy kiểm tra file model.tflite trong folder.")
    exit()

def send_telegram_alert(name, frame):
    photo_path = "snapshot.jpg"
    cv2.imwrite(photo_path, frame) 
    
    msg = f"🔔 THÔNG BÁO: {name} đã xuất hiện!"
    
    try:
        # SỬA LỖI TẠI ĐÂY: Dùng biến TELEGRAM_TOKEN đã khai báo ở trên
        base_url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}"
        
        # Gửi tin nhắn
        requests.post(f"{base_url}/sendMessage", 
                      data={"chat_id": CHAT_ID, "text": msg})
        
        # Gửi ảnh
        with open(photo_path, "rb") as photo:
            requests.post(f"{base_url}/sendPhoto", 
                          data={"chat_id": CHAT_ID}, files={"photo": photo})
        print(f"✅ Đã gửi báo động Telegram cho {name}")
    except Exception as e:
        print(f"❌ Lỗi gửi Telegram: {e}")

# ==========================================
# 3. VÒNG LẶP XỬ LÝ CAMERA
# ==========================================
cap = cv2.VideoCapture(0)
last_sent_time = {}
cooldown = 60 

print("Hệ thống đang quét... Nhấn 'q' để thoát.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Không thể kết nối với Camera!")
        break

    # Tiền xử lý ảnh
    img = cv2.resize(frame, (96, 96))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0 
    img = np.expand_dims(img, axis=0) 

    # Chạy AI dự đoán
    interpreter.set_tensor(input_details[0]['index'], img)
    interpreter.invoke()
    prediction = interpreter.get_tensor(output_details[0]['index'])[0]
    
    idx = np.argmax(prediction)
    confidence = prediction[idx]

    if confidence > 0.90:
        name = LABELS[idx]
        
        cv2.putText(frame, f"{name} {int(confidence*100)}%", (20, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.rectangle(frame, (0,0), (frame.shape[1], frame.shape[0]), (0, 255, 0), 5)

        curr_time = time.time()
        if name not in last_sent_time or (curr_time - last_sent_time[name] > cooldown):
            send_telegram_alert(name, frame)
            last_sent_time[name] = curr_time
    else:
        cv2.putText(frame, "Scanning...", (20, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    cv2.imshow("He thong An ninh Vinh - Luong", frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()