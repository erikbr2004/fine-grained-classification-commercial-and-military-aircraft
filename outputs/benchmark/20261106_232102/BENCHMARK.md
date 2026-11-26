# Benchmark de inferencia (20261106_232102)
Entrada 224x224; lote 1 sequencial; 50 repeticoes de aquecimento; P50/P95 sobre 500 medidas na GPU (CPU: menos repeticoes). Pipeline completo = arquivo em disco -> classe prevista, em imagens da validacao. Meta de engenharia: P95 <= 100 ms.

Hardware: AMD Ryzen 7 9850X3D 8-Core Processor (8 nucleos), 61.61 GB RAM, GPU AMD Radeon RX 9070 XT (15.92 GB), Windows-11-10.0.26200-SP0; torch 2.9.1+rocm7.2.1 (HIP 7.2.53211-158bd99533).

| modelo | dispositivo | precisao | parametros | forward lote 1 P50 (ms) | forward lote 1 P95 (ms) | pipeline lote 1 P50 (ms) | pipeline lote 1 P95 (ms) | P95 <= 100 ms | img/s lote 1 | img/s lote 32 | img/s lote 128 | pico VRAM inferencia (MB) | RAM do processo (MB) | pesos fp32 (MB) | checkpoint (MB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ResNet-50 | cuda | float16 | 23665805 | 4.3900 | 4.7800 | 7.4100 | 16.3700 | sim | 278.7000 | 3366.0000 | 2884.1000 | 879.0000 | 1027 | 90.5000 | None |
| ResNet-50 | cpu | float32 | 23665805 | 15.2700 | 16.6000 | 17.2600 | 25.0100 | sim | 67.1000 | 83.1000 | n/a | n/a | 1595 | 90.5000 | None |
| ConvNeXt-Tiny | cuda | float16 | 27879341 | 4.5000 | 4.9800 | 7.7400 | 16.4000 | sim | 259.0000 | 900.1000 | 883.5000 | 1289.0000 | 1655 | 106.4000 | None |
| ConvNeXt-Tiny | cpu | float32 | 27879341 | 987.5800 | 1137.3000 | 953.9700 | 1094.2300 | nao | 1.0000 | 4.8000 | n/a | n/a | 1852 | 106.4000 | None |
| MobileNetV4-Conv-Medium | cuda | bfloat16 | 8533149 | 7.1600 | 7.8700 | 9.1000 | 18.5100 | sim | 145.6000 | 1753.8000 | 1513.1000 | 650.0000 | 1939 | 32.8000 | None |
| MobileNetV4-Conv-Medium | cpu | float32 | 8533149 | 18.9800 | 19.7900 | 20.9800 | 28.8300 | sim | 53.1000 | 321.5000 | n/a | n/a | 2017 | 32.8000 | None |
| DINOv3 ViT-S+/16 | cuda | bfloat16 | 28712909 | 7.3900 | 7.9800 | 9.3200 | 18.5300 | sim | 143.7000 | 2148.4000 | 2068.1000 | 771.0000 | 1982 | 109.5000 | None |
| DINOv3 ViT-S+/16 | cpu | float32 | 28712909 | 498.7500 | 563.5900 | 509.5300 | 568.5800 | nao | 2.0000 | 3.3000 | n/a | n/a | 2051 | 109.5000 | None |
