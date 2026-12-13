# Smart Traffic Light

Prototipe sistem pengaturan lampu lalu lintas adaptif berbasis *Computer Vision* (YOLO26) dan antarmuka desktop Python/Tkinter. Sistem ini membaca umpan visual dari 2 hingga 4 sumber (stream CCTV langsung, rekaman video lokal, maupun foto lokal), mendeteksi dan melacak empat kelas kendaraan, menghitung beban antrean dalam satuan *Passenger Car Equivalent* (PCE), serta mengatur durasi lampu hijau secara proporsional.

## Fitur Utama

* **Deteksi Multi-Kelas Real-Time:** Mendeteksi **Bus**, **Mobil**, **Motor**, dan **Truk** menggunakan model YOLO26 dengan dukungan pergantian model langsung di antarmuka (`stls` berbasis YOLO26s sebagai *default* dan `stln` berbasis YOLO26n).

* **Akselerasi Perangkat Keras & Auto-Export OpenVINO:** Memprioritaskan GPU NVIDIA (CUDA FP16) apabila tersedia. Jika berjalan pada CPU, sistem otomatis mengekspor berkas `.pt` menjadi folder model OpenVINO (`stls_openvino_model` / `stln_openvino_model`) secara otomatis saat pertama kali dipilih.

* **Kalibrasi Area Pantau (ROI) & Arah Gerak:**

  * *Region of Interest* (ROI) berbentuk poligon bebas untuk memfokuskan deteksi hanya pada badan jalan yang dipantau.

  * Vektor arah gerak lintas *frame* untuk membedakan kendaraan yang **Mendekat** (dihitung sebagai beban antrean) dan **Menjauh** (diabaikan).

* **Perhitungan Beban PCE & Kontrol Fase Adaptif:**

  * Mengonversi jumlah kendaraan menjadi beban lalu lintas: **Motor (`0,4`)**, **Mobil (`1,0`)**, **Bus (`2,0`)**, dan **Truk (`2,5`)**.

  * Mendukung mode fase **2 jalur** (pengelompokan kamera ganjil & genap) dan **1 jalur** (bergiliran satu per satu).

  * **Mode Siaga Merah Semua (*All-Red*):** Menahan lampu merah di seluruh jalur saat persimpangan kosong dan langsung melayani jalur ketika kendaraan terdeteksi mendekat.

## Struktur Direktori

Pastikan struktur berkas di folder proyek Anda tersusun seperti berikut agar model dapat dimuat secara otomatis:

```
Smart_Traffic_Light/
├── smart_traffic_light.py/
├── stls.pt
├── stln.pt
├── stls_openvino_model/
├── stln_openvino_model/
└── README.md

```

## Prasyarat Sistem

* **Python:** Versi `3.9` hingga `3.12` (disarankan `3.10` atau `3.11`).

* **Sistem Operasi:** Windows 10/11, Linux, atau macOS (dengan dukungan GUI Tkinter).

* **Perangkat Keras:**

  * *Disarankan:* GPU NVIDIA dengan dukungan CUDA untuk inferensi 4 kamera secara mulus.

  * *Alternatif:* CPU multi-core dengan runtime OpenVINO untuk inferensi CPU yang lebih cepat.

## Instalasi

1. **Kloning atau unduh repositori proyek:**

   ```
   git clone https://github.com/AlexanderSP-GH/Smart_Traffic_Light.git
   cd Smart_Traffic_Light
   
   ```

2. **(Disarankan) Buat dan aktifkan *virtual environment*:**

   * **Windows:**

     ```
     python -m venv venv
     venv\Scripts\activate
     
     ```

   * **Linux / macOS:**

     ```
     python3 -m venv venv
     source venv/bin/activate
     
     ```

3. **Pasang library yang dibutuhkan:**

   ```
   pip install opencv-python numpy torch Pillow ultralytics
   
   ```

   * **Jika menjalankan di CPU (untuk akselerasi OpenVINO otomatis):**

     ```
     pip install "ultralytics[export-openvino]"
     
     ```

   * **Jika menggunakan GPU NVIDIA (CUDA):** Jika `pip install torch` memasang versi CPU secara *default*, pasang PyTorch versi CUDA sesuai versi driver Anda melalui [pytorch.org](https://pytorch.org/get-started/locally/).

   * **Jika menggunakan Linux (Ubuntu/Debian):** Jika muncul galat terkait Tkinter, pasang paket sistem dengan `sudo apt-get install python3-tk`.

4. **Siapkan berkas model:**

   * Letakkan `stls.pt` dan `stln.pt` di direktori yang sama dengan `smart_traffic_light.py`.

   * Jika Anda memiliki folder OpenVINO dari model versi lama (misalnya `stl_openvino_model`), **hapus terlebih dahulu** agar tidak tertukar dengan model terbaru.

## Cara Menjalankan Program

Jalankan skrip aplikasi dari terminal di dalam folder proyek:

```
python smart_traffic_light.py

```

*(Atau `py smart_traffic_light.py` pada Windows).*

### Setup Model OpenVINO (Mode CPU)

* **Otomatis:** Jika paket `openvino` sudah terpasang dan komputer tidak menggunakan GPU CUDA, aplikasi akan otomatis membuat folder `stls_openvino_model` saat pertama kali dijalankan (status bilah kanan atas akan menampilkan *"Mengekspor stls ke OpenVINO..."*). Hal yang sama berlaku saat Anda mengganti pilihan model ke `stln`.

* **Manual via Terminal (Opsional):** Anda juga dapat mengekspornya lebih awal sebelum menjalankan aplikasi:

  ```
  yolo export model=stls.pt format=openvino imgsz=640
  yolo export model=stln.pt format=openvino imgsz=640
  
  ```

  Pastikan folder hasil ekspor bernama persis `stls_openvino_model` dan `stln_openvino_model` di direktori utama aplikasi.

## Panduan Penggunaan Antarmuka

1. **Bilah Kontrol Atas:**

   * **Model:** Pilih antara `stls` (akurasi/ketahanan latar belakang lebih baik) atau `stln` (lebih ringan).

   * **Jumlah kamera:** Pilih jumlah tampilan jalur aktif (`2`, `3`, atau `4` kamera).

   * **Mode fase:** Pilih `2 jalur` (kamera 1 & 3 berpasangan dengan kamera 2 & 4) atau `1 jalur` (setiap jalur mendapat giliran terpisah).

   * **Sisi Kanan:** Menampilkan status pemuatan/ekspor model, total beban PCE saat ini, serta sisa waktu alokasi lampu hijau atau status transisi.

2. **Mengatur Sumber Video Tiap Jalur:**

   * Gunakan *dropdown* di pojok kiri atas tiap panel kamera untuk memilih aliran CCTV ATCS bawaan atau klik **`Pilih File`** untuk memuat rekaman video (`.mp4`, `.avi`, `.mov`, `.mkv`, dll.) maupun foto uji (`.jpg`, `.png`, dll.).

3. **Kalibrasi Area Pantau (`Atur area` / ROI):**

   * Klik tombol **`Atur area`** pada panel kamera.

   * **Klik kiri** beberapa titik di layar kamera untuk membentuk poligon area badan jalan (minimal 3 titik).

   * **Klik kanan** untuk mengunci area ROI. Objek di luar area ini akan diabaikan.

4. **Kalibrasi Arah Gerak (`Atur arah`):**

   * Klik tombol **`Atur arah`** pada panel kamera.

   * **Klik kiri** pada titik awal laju kendaraan (hulu), lalu **klik kiri** pada titik tujuan kendaraan menuju persimpangan (garis henti).

   * Kendaraan yang bergerak searah panah akan ditandai **hijau (`Mendekat`)** dan dihitung ke beban PCE, sedangkan kendaraan berlawanan arah ditandai **oranye (`Menjauh`)** dan tidak dihitung.

## Pemecahan Masalah (*Troubleshooting*)

* **Pesan *"File model tidak ditemukan"*:** Pastikan berkas `stls.pt` dan `stln.pt` berada tepat di folder yang sama dengan `smart_traffic_light.py`.

* **Proses ekspor OpenVINO tidak berjalan otomatis di CPU:** Pastikan pustaka `openvino` sudah terpasang (`pip install "ultralytics[export-openvino]"`). Jika belum terpasang, aplikasi tetap berjalan menggunakan berkas `.pt` di CPU.

* **Stream CCTV bertuliskan *"Stream terputus, menyambungkan ulang..."*:** Beberapa server CCTV publik membatasi koneksi atau sedang *offline*. Coba ganti ke pilihan CCTV lain atau gunakan opsi **`Pilih File`** untuk pengujian lokal.

* **Tampilan patah-patah saat 4 kamera aktif:** Kurangi jumlah kamera menjadi `2` atau `3`, ganti model ke `stln`, atau pastikan GPU CUDA / OpenVINO aktif.

## Batasan Penggunaan

Aplikasi ini merupakan **prototipe simulasi perangkat lunak** untuk keperluan penelitian dan evaluasi akademis. Sistem ini tidak mengirimkan sinyal kendali ke perangkat keras lampu lalu lintas fisik dan tidak boleh digunakan untuk mengatur lalu lintas jalan umum tanpa pengujian keselamatan, kalibrasi lapangan, serta sertifikasi dari instansi berwenang.