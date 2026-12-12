# Hand Gesture Overlay

Mendeteksi Gesture tangan melalui webcam (atau gambar/video).

Terdapat beberapa Gesture yang memiliki action:

1. **Dislike Gesture**
   
   Action yang dimiliki oleh **Dislike Gesture** ini adalah menampilkan sebuah overlay *hujan dan awan mendung*.
   
   ![demo rain](output/demo_frame.png)

2. **Love Gesture**
   
   Action yang dimiliki oleh **Love Gesture** ini adalah menampilkan sebuah overlay *Flying Love, Sparkle, dan glow*.
   
   ![demo love](output/demo_love.png)

3. **Metal Gesture**
   
   Action yang dimiliki oleh **Metal Gesture** ini adalah menampilkan sebuah overlay *lampu disco dan partikel-partikel*.
   
   ![demo disco](output/demo_disco.png)


## Instalasi

Butuh Python 3.10+ (diuji di 3.13), UV (*Recomended*), dan webcam.

```bash
cd hand-gesture-overlay
uv venv .venv
uv add -r requirements.txt

# model hand landmarker
mkdir -p models
curl -L -o models/hand_landmarker.task \ https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
```

## Pemakaian

```bash
Defaultnya `--gesture auto`:
uv run main.py

# or if u want to try per gesture , u can change --gesture auto/love/metal/dislike

uv run main.py --gesture <gesture>

```

Tekan `q` atau `Esc` untuk keluar dari preview.

*Thanks, have fun*