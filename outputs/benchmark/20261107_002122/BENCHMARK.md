# Benchmark de inferencia (20261107_002122)
Entrada 224x224; lote 1 sequencial; 50 repeticoes de aquecimento; P50/P95 sobre 500 medidas na GPU (CPU: menos repeticoes). Pipeline completo = arquivo em disco -> classe prevista, em imagens da validacao. Meta de engenharia: P95 <= 100 ms.

Na CPU, as camadas lineares sao calculadas como convolucao 1x1 pelo oneDNN: a build do PyTorch ROCm para Windows nao tem MKL, e o OpenBLAS dela deixava ConvNeXt e ViT ~30x mais lentos que o real. A conta e a mesma; maior diferenca nos logits entre os dois caminhos: ResNet-50 0.0e+00, ConvNeXt-Tiny 2.8e-07, MobileNetV4-Conv-Medium 0.0e+00, DINOv3 ViT-S+/16 1.0e-09.

Hardware: AMD Ryzen 7 9850X3D 8-Core Processor (8 nucleos), 61.61 GB RAM, GPU AMD Radeon RX 9070 XT (15.92 GB), Windows-11-10.0.26200-SP0; torch 2.9.1+rocm7.2.1 (HIP 7.2.53211-158bd99533).

| modelo | dispositivo | precisao | parametros | forward lote 1 P50 (ms) | forward lote 1 P95 (ms) | pipeline lote 1 P50 (ms) | pipeline lote 1 P95 (ms) | P95 <= 100 ms | img/s lote 1 | img/s lote 32 | img/s lote 128 | pico VRAM inferencia (MB) | RAM do processo (MB) | pesos fp32 (MB) | checkpoint (MB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ResNet-50 | cuda | float16 | 23665805 | 4.4700 | 5.1600 | 7.7500 | 16.8000 | sim | 203.0000 | 3355.6000 | 2882.6000 | 879.0000 | 1024 | 90.5000 | None |
| ResNet-50 | cpu | float32 | 23665805 | 15.7400 | 16.7200 | 18.2000 | 26.0800 | sim | 64.1000 | 81.0000 | n/a | n/a | 1590 | 90.5000 | None |
| ConvNeXt-Tiny | cuda | float16 | 27879341 | 5.9700 | 6.5500 | 8.0900 | 17.3000 | sim | 197.8000 | 899.4000 | 880.8000 | 1289.0000 | 1637 | 106.4000 | None |
| ConvNeXt-Tiny | cpu | float32 | 27879341 | 33.4300 | 34.1800 | 35.4200 | 43.3300 | sim | 30.6000 | 42.1000 | n/a | n/a | 1821 | 106.4000 | None |
| MobileNetV4-Conv-Medium | cuda | bfloat16 | 8533149 | 7.0800 | 7.9200 | 9.2900 | 18.1400 | sim | 146.8000 | 1743.1000 | 1505.9000 | 650.0000 | 1973 | 32.8000 | None |
| MobileNetV4-Conv-Medium | cpu | float32 | 8533149 | 19.4100 | 20.1700 | 21.9900 | 30.0100 | sim | 52.0000 | 321.9000 | n/a | n/a | 2014 | 32.8000 | None |
| DINOv3 ViT-S+/16 | cuda | bfloat16 | 28712909 | 7.3900 | 8.1000 | 9.5400 | 18.9500 | sim | 143.4000 | 2137.0000 | 2047.9000 | 771.0000 | 2021 | 109.5000 | None |
| DINOv3 ViT-S+/16 | cpu | float32 | 28712909 | 70.7200 | 74.5800 | 73.8400 | 84.1400 | sim | 14.1000 | 18.2000 | n/a | n/a | 2047 | 109.5000 | None |
