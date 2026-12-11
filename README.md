# Hand Gesture Overlay

Deteksi gesture tangan lewat webcam (atau video/gambar). Saat gesture **dislike**
(jempol ke bawah) terdeteksi, muncul overlay **hujan + awan mendung transparan**
di atas gambar kamera — tanpa background, hanya awan dan garis hujan.

![demo](output/demo_frame.png)

## Fitur

- Deteksi tangan dengan **MediaPipe HandLandmarker** (21 landmark).
- Klasifikasi gesture: `dislike`, `like`, `open_palm`, `fist`, `peace`, `point`.
- Debounce/hysteresis supaya overlay tidak berkedip.
- Overlay animasi: awan badai bergerak pelan + hujan miring dengan splash.
- Bisa jalan di webcam, file video, atau satu gambar.
- Opsi preview, rekam video, skeleton tangan, dan HUD.

## Instalasi

Butuh Python 3.10+ (diuji di 3.13) dan webcam kalau mau mode kamera.

```bash
cd hand-gesture-overlay
uv venv .venv
uv pip install --python .venv/bin/python -r requirements.txt

# model hand landmarker
mkdir -p models
curl -L -o models/hand_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
```

Tanpa `uv`, pakai `python -m venv .venv && .venv/bin/pip install -r requirements.txt`.

## Pemakaian

```bash
# webcam + preview (default, gambar di-mirror)
.venv/bin/python main.py

# webcam tanpa preview, rekam 10 detik ke file
.venv/bin/python main.py --no-display --record output/demo.mp4 --duration 10

# satu gambar (untuk testing cepat)
.venv/bin/python main.py --image assets/test_thumbs_down.jpg --hud --landmarks

# file video
.venv/bin/python main.py --video input.mp4 --no-display --record output/hasil.mp4

# kamera HP lewat Wi-Fi (MJPEG/RTSP)
.venv/bin/python main.py --url http://192.168.1.10:8080/video --display --mirror
```

### Pakai kamera HP (portable, tanpa install driver)

Cara paling portable: pakai aplikasi kamera di HP yang menyediakan stream
MJPEG/RTSP lewat Wi-Fi, lalu arahkan `--url` ke situ. Tidak perlu kernel module.

1. HP dan laptop harus di jaringan Wi-Fi yang sama.
2. Android: install **IP Webcam**, buka, pilih **Start server**. URL muncul
   di layar, biasanya `http://IP-HP:8080/video`.
   iPhone: pakai aplikasi "IP camera"/"RTSP camera" apa pun yang menampilkan
   URL stream (MJPEG atau RTSP).
3. Tes dulu dari laptop: buka URL-nya di browser. Kalau gambar muncul,
   aplikasi ini juga bisa membacanya.
4. Jalankan:

```bash
# preview + mirror (cocok untuk kamera depan)
.venv/bin/python main.py --url http://192.168.1.10:8080/video --display --mirror

# rekam tanpa preview
.venv/bin/python main.py --url http://192.168.1.10:8080/video --no-display --record output/hp.mp4
```

Kalau port diblokir firewall, izinkan dulu (mis. `sudo ufw allow 8080/tcp`).

Kalau butuh HP tampil sebagai webcam biasa (`/dev/videoN`) supaya bisa dipakai
Zoom/browser, itu perlu `v4l2loopback` (kernel module, butuh sudo) plus klien
seperti Iriun Webcam/DroidCam/OBS Virtual Camera. Itu kurang portable karena
terikat kernel dan driver; untuk aplikasi ini `--url` sudah cukup.

Opsi penting:

| Opsi | Fungsi |
| --- | --- |
| `--gesture dislike` | gesture pemicu overlay (default `dislike`) |
| `--camera 0` | indeks kamera |
| `--url URL` | stream kamera HP / IP camera (MJPEG/RTSP) |
| `--width 1280 --height 720` | resolusi kamera |
| `--mirror` / `--no-mirror` | mirror gambar (default: on untuk kamera) |
| `--landmarks` | gambar skeleton tangan |
| `--hud` | tampilkan label gesture + FPS |
| `--record FILE` | simpan hasil ke video MP4 |
| `--duration N` | berhenti setelah N detik |
| `--strength 0..1` | intensitas overlay untuk mode gambar |

Tekan `q` atau `Esc` untuk keluar dari preview.

## Cara kerjanya

1. Frame diambil dari kamera/video, lalu dijalankan lewat HandLandmarker.
2. `gestures.py` mengubah 21 landmark jadi pose boolean:
   - jari dianggap **terentang** kalau ujung jari lebih jauh dari pergelangan
     daripada sendi PIP-nya;
   - jempol dianggap **terentang** kalau ujungnya cukup jauh dari pergelangan
     dan panjang segmen jempol proporsional dengan ukuran telapak.
3. Jempol terentang + empat jari lain mengepal = gesture jempol. Kalau ujung
   jempol di bawah pergelangan → `dislike`, di atas → `like`.
4. `GestureStabilizer` memakai voting 7 frame (5 untuk aktif, ≤2 untuk lepas).
5. `overlay.py` menyusun canopy awan transparan (tint gelap + fade vertikal)
   dan partikel hujan, lalu meng-composite dengan `cv2.blendLinear`.

Aspect ratio frame ikut dikoreksi saat menghitung jarak, karena landmark
dinormalisasi per sumbu (x dibagi lebar, y dibagi tinggi).

## Testing

```bash
.venv/bin/python tests/test_pipeline.py
```

Test yang jalan (14 cek):

- deteksi tangan pada foto uji;
- foto jempol ke bawah → `dislike`, landmark yang dibalik vertikal → `like`;
- hysteresis stabilizer (aktif setelah 5 vote, lepas setelah cukup banyak miss);
- overlay: identitas saat strength 0, awan menggelapkan area atas, hujan
  menyentuh seluruh frame;
- pipeline gambar end-to-end (output PNG tertulis);
- pipeline video end-to-end (24 frame sintetis, hasil rekaman tertulis).

Catatan: kamera fisik tidak bisa diakses di lingkungan pengujian, jadi mode
webcam belum diuji langsung di sini. Jalur video diuji dengan file video
sintetis dan deteksi tangan diuji dengan foto asli.

## Aset

- `assets/clouds.png` — [Clouds (transparent).png](https://commons.wikimedia.org/wiki/File:Clouds_(transparent).png), Wikimedia Commons.
- `assets/storm_layer.png` — diturunkan dari [Transparent Stormy Weather Clouds Map.png](https://commons.wikimedia.org/wiki/File:Transparent_Stormy_Weather_Clouds_Map.png), Wikimedia Commons.
- `assets/test_thumbs_down.jpg` — [Jempol Ngadep Bawah (cropped).jpg](https://commons.wikimedia.org/wiki/File:Jempol_Ngadep_Bawah_(cropped).jpg), Wikimedia Commons.
- `models/hand_landmarker.task` — MediaPipe Hand Landmarker (Google).

Aset Wikimedia punya lisensi bebas masing-masing; cek halaman filenya untuk
syarat atribusi.

## Batasan

- Classifier gesture itu heuristik berbasis geometri 2D, bukan model gesture
  terlatih. Paling akurat saat tangan tegak menghadap kamera dan jempol jelas
  mengarah ke bawah.
- Satu tangan per frame (`num_hands=1`).
- Jika ingin gesture lain memicu overlay, ganti `--gesture` (mis. `peace`).
