# Computer Vision OCR with VLM and LM Studio

## Deskripsi

Project ini merupakan implementasi Optical Character Recognition (OCR) pada plat nomor kendaraan menggunakan Visual Language Model (VLM).

Model VLM dijalankan menggunakan LM Studio dan diintegrasikan dengan bahasa pemrograman Python melalui API yang kompatibel dengan OpenAI API.

Project ini menggunakan dataset Indonesian License Plate Recognition Dataset untuk melakukan pengujian terhadap 100 gambar plat nomor kendaraan.

---

## Tujuan

Tujuan project ini adalah:

1. Menggunakan Visual Language Model untuk membaca karakter pada plat nomor kendaraan.
2. Mengintegrasikan Python dengan LM Studio.
3. Mengirimkan gambar plat nomor ke model VLM.
4. Membandingkan hasil prediksi model dengan ground truth dari dataset.
5. Menghitung Character Error Rate (CER).
6. Menyimpan hasil evaluasi ke dalam file CSV.

---

## Teknologi yang Digunakan

- Python
- LM Studio
- LLaVA 1.6 Mistral 7B
- OpenAI-compatible API
- Pillow
- RapidFuzz
- Python-dotenv

---

## Arsitektur Sistem

```text
Dataset Image
      |
      v
Python Program
      |
      | Image + Prompt
      v
LM Studio API
      |
      v
LLaVA 1.6 Mistral 7B
      |
      v
OCR Prediction
      |
      v
Compare with Ground Truth
      |
      v
Calculate CER
      |
      v
results.csv