# Benchmark de inferencia (20261106_230238)
Entrada 224x224; lote 1 sequencial; 50 repeticoes de aquecimento; P50/P95 sobre 500 medidas na GPU (CPU: menos repeticoes). Pipeline completo = arquivo em disco -> classe prevista, em imagens da validacao. Meta de engenharia: P95 <= 100 ms.

Hardware: AMD Ryzen 7 9850X3D 8-Core Processor (8 nucleos), 61.61 GB RAM, GPU AMD Radeon RX 9070 XT (15.92 GB), Windows-11-10.0.26200-SP0; torch 2.9.1+rocm7.2.1 (HIP 7.2.53211-158bd99533).

| modelo | dispositivo | precisao | parametros | forward lote 1 P50 (ms) | forward lote 1 P95 (ms) | pipeline lote 1 P50 (ms) | pipeline lote 1 P95 (ms) | P95 <= 100 ms | img/s lote 1 | img/s lote 32 | img/s lote 128 | pico VRAM inferencia (MB) | RAM do processo (MB) | pesos fp32 (MB) | checkpoint (MB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ResNet-50 | cuda | float16 | 23665805 | 4.2900 | 4.6700 | 7.5300 | 16.8300 | sim | 273.3000 | 3375.2000 | 2888.5000 | 879.0000 | 1029 | 90.5000 | None |
| ResNet-50 | cpu | float32 | 23665805 | 14.8400 | 16.4300 | 17.8100 | 25.8300 | sim | 68.3000 | 80.2000 | n/a | n/a | 1563 | 90.5000 | None |
| ConvNeXt-Tiny | cuda | float16 | 27879341 | 5.9800 | 6.4500 | 8.1400 | 17.3400 | sim | 196.8000 | 902.2000 | 878.9000 | 1289.0000 | 1611 | 106.4000 | None |
| ConvNeXt-Tiny | cpu | float32 | 27879341 | 969.2900 | 1093.2700 | 979.5700 | 1215.3500 | nao | 1.1000 | 4.8000 | n/a | n/a | 1840 | 106.4000 | None |
| MobileNetV4-Conv-Medium | cuda | bfloat16 | 8533149 | 7.0600 | 7.9200 | 9.1400 | 18.3100 | sim | 146.8000 | 1744.8000 | 1507.0000 | 650.0000 | 1979 | 32.8000 | None |
| MobileNetV4-Conv-Medium | cpu | float32 | 8533149 | 19.0200 | 19.7600 | 21.1600 | 28.6000 | sim | 53.0000 | 320.6000 | n/a | n/a | 2059 | 32.8000 | None |
| DINOv3 ViT-S+/16 | cuda | bfloat16 | 28712909 | 7.4100 | 8.2000 | 9.3100 | 18.7000 | sim | 142.8000 | 2150.9000 | 2055.1000 | 771.0000 | 2015 | 109.5000 | None |
| DINOv3 ViT-S+/16 | cpu | float32 | 28712909 | 502.6000 | 564.6500 | 514.0500 | 564.0500 | nao | 2.0000 | 3.2000 | n/a | n/a | 2084 | 109.5000 | None |
