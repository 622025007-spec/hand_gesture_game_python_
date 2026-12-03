import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import cv2
import numpy as np
import pygame
import random
import tf_keras as keras

# 1. Memuat Model Keras & Label dari Teachable Machine
np.set_printoptions(suppress=True)
model = keras.models.load_model("keras_model.h5", compile=False)
with open("labels.txt", "r") as f:
    class_names = [line.strip().split(" ", 1)[1].lower() for line in f.readlines()]

# 2. Inisialisasi Kamera
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

# 3. Inisialisasi Pygame
pygame.init()
WIDTH, HEIGHT = 600, 700
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Game Penangkap Bola Emas - Kontrol Botol")
clock = pygame.time.Clock()
font = pygame.font.SysFont("Arial", 26, bold=True)

# Karakter Pemain
player_w, player_h = 90, 25
player_x = WIDTH // 2 - player_w // 2
player_y_ground = HEIGHT - 60
player_y = player_y_ground
player_speed = 11

# Variabel Lompat
is_jumping = False
jump_vel = 0
gravity = 1.2

# Bola Emas yang Jatuh
coin_radius = 18
coin_x = random.randint(40, WIDTH - 40)
coin_y = -20
coin_speed = 5

score = 0
running = True

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    # 4. Baca Frame Kamera & Balik Horizontal (Mirror seperti Teachable Machine)
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)

    # Resize ke 224x224 & ubah warna BGR (OpenCV) ke RGB (Teachable Machine)
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img_rgb, (224, 224), interpolation=cv2.INTER_AREA)
    img_array = np.asarray(img, dtype=np.float32).reshape(1, 224, 224, 3)
    normalized_img = (img_array / 127.5) - 1

    prediction = model.predict(normalized_img, verbose=0)
    index = np.argmax(prediction)
    gesture = class_names[index]
    confidence = prediction[0][index]

    # Tampilkan Jendela Kamera Kecil untuk Monitoring
    cam_display = cv2.resize(frame, (320, 240))
    label_text = f"{gesture.upper()} ({confidence*100:.1f}%)"
    cv2.putText(cam_display, label_text, (10, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    cv2.imshow("Kamera Kontrol Botol (Tekan Q untuk Keluar)", cam_display)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        running = False

    # 5. Kontrol Gerakan Pemain (Dengan sensitivitas ekstra untuk kelas 'kanan')
    prob_kanan = 0.0
    for idx_cls, nama_cls in enumerate(class_names):
        if "kanan" in nama_cls:
            prob_kanan = prediction[0][idx_cls]

    if prob_kanan > 0.35:
        player_x += player_speed
        gesture = "kanan"
        confidence = prob_kanan
    elif confidence > 0.60:
        if "kiri" in gesture:
            player_x -= player_speed
        elif "lompat" in gesture and not is_jumping:
            is_jumping = True
            jump_vel = -20

    # Batasi agar pemain tidak keluar layar
    player_x = max(0, min(WIDTH - player_w, player_x))

    # Fisika Lompat
    if is_jumping:
        player_y += jump_vel
        jump_vel += gravity
        if player_y >= player_y_ground:
            player_y = player_y_ground
            is_jumping = False

    # Gerakan Bola Emas
    coin_y += coin_speed
    if coin_y > HEIGHT:
        coin_y = -20
        coin_x = random.randint(40, WIDTH - 40)

    # Deteksi Tabrakan (Menangkap Bola)
    player_rect = pygame.Rect(player_x, player_y, player_w, player_h)
    coin_rect = pygame.Rect(coin_x - coin_radius, coin_y - coin_radius,
                            coin_radius * 2, coin_radius * 2)
    if player_rect.colliderect(coin_rect):
        score += 10
        coin_y = -20
        coin_x = random.randint(40, WIDTH - 40)
        coin_speed = min(11, 5 + score // 50)

    # 6. Gambar Tampilan Game
    screen.fill((25, 30, 45))
    pygame.draw.rect(screen, (60, 70, 90), (0, HEIGHT - 35, WIDTH, 35))
    pygame.draw.rect(screen, (0, 200, 255), player_rect, border_radius=8)
    pygame.draw.circle(screen, (255, 215, 0), (coin_x, int(coin_y)), coin_radius)

    score_text = font.render(f"Skor: {score}", True, (255, 255, 255))
    status_text = font.render(f"Status Botol: {gesture.upper()} ({confidence*100:.0f}%)", True, (0, 255, 150))
    screen.blit(score_text, (20, 20))
    screen.blit(status_text, (20, 55))

    pygame.display.flip()
    clock.tick(30)

cap.release()
cv2.destroyAllWindows()
pygame.quit()