# Hand Gesture Overlay

Deteksi gesture tangan lewat webcam (atau video/gambar). Saat gesture **dislike**
(jempol ke bawah) terdeteksi, muncul overlay **hujan + awan mendung transparan**
di atas gambar kamera. Saat dua tangan membentuk **hati (love)**, muncul overlay
**hati-hati pink yang melayang** dengan glow dan sparkle. Saat tangan membentuk
**metal/horns** (telunjuk + kelingking), muncul overlay **lampu disco berwarna**
yang berputar. Semuanya transparan — tanpa background, hanya partikel yang
di-composite di atas kamera.

![demo love](output/demo_love.png)

![demo disco](output/demo_disco.png)

## Fitur

- Deteksi tangan dengan **MediaPipe HandLandmarker** (21 landmark), bisa
  banyak tangan sekaligus (`--hands`, default 4).
- Klasifikasi gesture: `dislike`, `like`, `open_palm`, `fist`, `peace`, `point`.
  Hanya pose yang ada di daftar ini yang dilaporkan dan memicu overlay.
- Gesture dua tangan: `love` (dua tangan membentuk hati).
- Gesture `metal` (horns) dengan overlay lampu disco.
- Mode `auto` (default): satu run langsung merespons beberapa gesture —
  `dislike` memicu badai, `love` memicu hati, `metal` memicu disco.
- Overlay disco ditahan **5 detik** setelah gesture metal hilang (`--hold`);
  badai dan hati tetap langsung memudar begitu gesture dilepas.
- Debounce/hysteresis supaya overlay tidak berkedip.
- Overlay animasi: awan badai + hujan, hati berlapis yang melayang (bokeh di
  belakang, tajam di depan) dengan glow detak jantung + sparkle, atau pesta
  disco: bola mirror berfaset, light shaft berwarna, laser yang bersilangan,
  spot berputar, glow lantai yang berdenyut, dan kunang-kunang hangat.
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

Defaultnya `--gesture auto`: jempol ke bawah memunculkan badai, hati dua tangan
memunculkan hati, horns memunculkan lampu disco. Contoh lain:

```bash
# webcam + preview (default: auto, gambar di-mirror)
.venv/bin/python main.py

# webcam tanpa preview, rekam 10 detik ke file
.venv/bin/python main.py --no-display --record output/demo.mp4 --duration 10

# satu gambar (untuk testing cepat)
.venv/bin/python main.py --image assets/test_thumbs_down.jpg --hud --landmarks

# love dua tangan (foto hati) dengan overlay hati
.venv/bin/python main.py --image assets/test_heart_hands.jpg \
  --gesture love --min-confidence 0.2 --hud --landmarks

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
| `--gesture auto` | `auto` = dislike→badai, love→hati, metal→disco; atau pilih satu gesture |
| `--effect auto\|storm\|love\|disco` | gaya overlay untuk `--gesture` eksplisit |
| `--hands 4` | maksimal tangan yang dilacak (lebih banyak = lebih berat) |
| `--min-confidence 0.4` | ambang keyakinan deteksi tangan |
| `--hold 5` | overlay disco tetap tampil N detik setelah gesture hilang (`0` = langsung) |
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
4. Dua tangan dianggap hati (`love`) kalau kedua jempol terentang, ujung telunjuk
   kedua tangan berdekatan dan berada di atas ujung jempol, dan pergelangan
   tangan berjauhan (supaya satu tangan yang dilipat tidak ikut terhitung).
   Telunjuk + kelingking terentang dengan jari tengah/manis terlipat = `metal`.
5. `GestureStabilizer` memakai voting 7 frame (5 untuk aktif, ≤2 untuk lepas).
6. `overlay.py` menyusun canopy awan transparan (tint gelap + fade vertikal)
   dan partikel hujan; untuk love, 110 hati berlapis (varian warna, versi bokeh
   untuk yang jauh), bloom pink yang berdenyut, dan sparkle; untuk disco, bola
   mirror berfaset yang berputar, light shaft yang menyapu dua arah, laser
   bersilangan, spot berwarna, glow lantai, dan kunang-kunang. Semua
   di-composite di atas frame.
7. Overlay disco ditahan `--hold` detik (default 5) setelah gesture terakhir,
   baru memudar; overlay lain langsung memudar.

Aspect ratio frame ikut dikoreksi saat menghitung jarak, karena landmark
dinormalisasi per sumbu (x dibagi lebar, y dibagi tinggi).

## Testing

```bash
.venv/bin/python tests/test_pipeline.py
```

Test yang jalan (42 cek):

- deteksi tangan pada foto uji;
- foto jempol ke bawah → `dislike`, landmark yang dibalik vertikal → `like`;
- dua tangan sintetis membentuk hati → `love`, tangan berjauhan → bukan hati;
- tangan horns → `metal`, otomatis memetakan ke efek disco;
- banyak tangan: pose yang dikenal dikumpulkan, pose asing diabaikan;
- sepasang tangan pembentuk hati tidak ikut memicu gesture satu tangan;
- hysteresis stabilizer (aktif setelah 5 vote, lepas setelah cukup banyak miss);
- overlay badai: identitas saat strength 0, awan menggelapkan area atas, hujan
  menyentuh seluruh frame;
- overlay love: identitas saat strength 0, hati terlihat, channel merah naik;
- overlay disco: identitas saat strength 0, lampu berwarna terlihat;
- pipeline gambar end-to-end (output PNG tertulis), termasuk foto hati → love;
- pipeline video end-to-end (24 frame sintetis, hasil rekaman tertulis).

Catatan: kamera fisik tidak bisa diakses di lingkungan pengujian, jadi mode
webcam belum diuji langsung di sini. Jalur video diuji dengan file video
sintetis dan deteksi tangan diuji dengan foto asli.

## Aset

- `assets/clouds.png` — [Clouds (transparent).png](https://commons.wikimedia.org/wiki/File:Clouds_(transparent).png), Wikimedia Commons.
- `assets/storm_layer.png` — diturunkan dari [Transparent Stormy Weather Clouds Map.png](https://commons.wikimedia.org/wiki/File:Transparent_Stormy_Weather_Clouds_Map.png), Wikimedia Commons.
- `assets/test_thumbs_down.jpg` — [Jempol Ngadep Bawah (cropped).jpg](https://commons.wikimedia.org/wiki/File:Jempol_Ngadep_Bawah_(cropped).jpg), Wikimedia Commons.
- `assets/test_heart_hands.jpg` — [Brewster Kahle hand heart 2025 01.jpg](https://commons.wikimedia.org/wiki/File:Brewster_Kahle_hand_heart_2025_01.jpg), Wikimedia Commons.
- `models/hand_landmarker.task` — MediaPipe Hand Landmarker (Google).

Aset Wikimedia punya lisensi bebas masing-masing; cek halaman filenya untuk
syarat atribusi.

## Batasan

- Classifier gesture itu heuristik berbasis geometri 2D, bukan model gesture
  terlatih. Paling akurat saat tangan tegak menghadap kamera dan jempol jelas
  mengarah ke bawah.
- Banyak tangan didukung (`--hands`, default 4); gesture love butuh kedua
  tangan terlihat utuh. Pose di luar daftar gesture diabaikan.
- Jika ingin gesture lain memicu overlay, ganti `--gesture` (mis. `peace`).
