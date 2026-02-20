# TinyTensor

Mikrodenetleyiciler (Arduino, ESP32) için bellek-verimli, çok tipli tensör kütüphanesi.

RAM kısıtlı gömülü sistemlerde yapay zeka modellerini (TinyML) çalıştırabilmek için **float32**, **float16** ve **int8 (quantized)** veri tiplerini tek bir `Tensor` yapısı içinde dinamik olarak saklayan C kütüphanesidir.

## Problem

Mikrodenetleyicilerde RAM çok kısıtlıdır. Standart `float` (32-bit) dizileri bu cihazların belleğini hızla doldurur.

| Cihaz | RAM | 64×64 Float32 Matris |
|-------|-----|----------------------|
| Arduino UNO | 2 KB | 16 KB — Sığmaz |
| ESP32 | 520 KB | 16 KB — Sığar ama sınırlı |

Quantization ile aynı veriyi **%75'e kadar** daha az bellekte saklayabiliriz.

## Mimari

```
┌────────────────────────────────────┐
│           Tensor Struct            │
├────────────────────────────────────┤
│  ┌──────────────────────────────┐  │
│  │     Union: TensorData       │  │
│  │  ┌───────┬────────┬───────┐ │  │
│  │  │float* │uint16* │int8*  │ │  │
│  │  │ f32   │  f16   │  q8   │ │  │
│  │  └───────┴────────┴───────┘ │  │
│  └──────────────────────────────┘  │
│  dtype      : FLOAT32|FLOAT16|INT8 │
│  rows, cols : boyut bilgisi        │
│  scale      : quantization ölçeği  │
│  zero_point : sıfır noktası        │
└────────────────────────────────────┘
```

**Union** sayesinde aynı bellek alanında duruma göre farklı veri tipleri saklanır. Hangi tipin aktif olduğu `dtype` enum'u ile takip edilir.

## Özellikler

- **Union tabanlı dinamik veri saklama** — Aynı struct içinde float32, float16 veya int8
- **IEEE 754 Half-Precision dönüşümü** — Bit manipülasyonu ile float32 ↔ float16
- **Affine Quantization** — float32 → int8 sıkıştırma (scale ve zero_point hesaplama)
- **Tip dönüşümü** — Herhangi bir tipten herhangi bir tipe dönüşüm
- **Matris çarpımı** — Farklı tipler arası çarpım desteği
- **Quantization hata analizi** — Ortalama ve maksimum hata ölçümü
- **Bellek raporlama** — Her tip için byte bazında bellek kullanımı

## Derleme ve Çalıştırma

```bash
gcc -o tiny_tensor main.c -lm -Wall
./tiny_tensor
```

## Örnek Çıktı

```
--- Bellek Karsilastirmasi ---
  FLOAT32 : 36 byte
  FLOAT16 : 18 byte (%50 tasarruf)
  INT8    : 9 byte (%75 tasarruf)

--- Quantization Hata Analizi ---
  FLOAT32 -> FLOAT16:
  Ortalama hata: 0.000149
  Maksimum hata: 0.000391

  FLOAT32 -> INT8:
  Ortalama hata: 0.001874
  Maksimum hata: 0.003137

--- Matris Carpimi ---
  Carpim Farki (F32 vs Q8):
  Ortalama hata: 0.002238
  Maksimum hata: 0.003686

--- Buyuk Tensor (64x64) ---
  FLOAT32 : 16384 byte (16 KB)
  FLOAT16 : 8192 byte (8 KB)
  INT8    : 4096 byte (4 KB)
  Arduino UNO (2KB RAM): F32=SIGMAZ, F16=SIGMAZ, INT8=SIGMAZ
```

## Demo Senaryoları

| # | Senaryo | Açıklama |
|---|---------|----------|
| 1 | Tensor Oluşturma | 3×3 float32 matris oluşturup veri yükleme |
| 2 | Tip Dönüşümleri | Float32 → Float16 ve Float32 → Int8 dönüşümü |
| 3 | Bellek Karşılaştırması | Aynı verinin farklı tiplerdeki bellek kullanımı |
| 4 | Quantization Hata Analizi | Tip dönüşümünün hassasiyet kaybı ölçümü |
| 5 | Matris Çarpımı | Float32 vs Int8 ile çarpım sonuç karşılaştırması |
| 6 | Büyük Tensor | 64×64 matrisin Arduino RAM simülasyonu |

## Temel Kavramlar

### Tensör
Çok boyutlu sayı dizisidir. Yapay zeka modellerinde ağırlıklar ve aktivasyonlar tensör olarak saklanır. 1D tensör = vektör, 2D tensör = matristir.

### Quantization
Yüksek hassasiyetli float32 değerleri düşük hassasiyetli int8 tamsayılara dönüştürme işlemidir. Bellek %75 azalır, kabul edilebilir düzeyde hassasiyet kaybı oluşur.

```
Float32:  0.5000  →  Quantize (int8):  96  →  Dequantize: 0.5020
          4 byte                       1 byte              hata: 0.0020
```

### Union
C dilinde aynı bellek alanını farklı veri tipleri için kullanan yapıdır. `TensorData` union'ı sayesinde tensor, duruma göre float32, float16 veya int8 dizisi saklayabilir.

## Dosya Yapısı

```
tiny-tensor/
├── main.c      # Tensor kütüphanesi + demo uygulaması
└── README.md
```

## Kullanılan Teknolojiler

- **Dil:** C (C99)
- **Derleyici:** GCC
- **AI Asistan:** Claude Opus (Anthropic) — Agentic kodlama yöntemiyle
- **Platform:** claude.ai

## Lisans

MIT License
