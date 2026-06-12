# TFM — Sintetizador Granular Neuronal

**Autor:** Fernando García Navarro  
**Proyecto:** Trabajo Fin de Máster  
**Área:** Deep Learning aplicado a síntesis y reconstrucción de audio

---

## 1. Descripción

Este repositorio reorganiza el notebook original del TFM en una estructura limpia, modular y reproducible. El proyecto estudia un sistema de síntesis/reconstrucción de audio basado en granos y modelos generativos profundos: VAE, RNN/GRU, PostNet y un discriminador adversarial opcional.

La motivación de esta refactorización es separar claramente:

- instalación de dependencias;
- descarga de datos;
- configuración de experimentos;
- definición de datasets;
- arquitectura del modelo;
- funciones de pérdida;
- entrenamiento;
- inferencia/reconstrucción;
- evaluación visual y auditiva.

El notebook deja de ser el núcleo del proyecto y pasa a ser una interfaz de ejecución/demostración.

---

## 2. Estructura del repositorio

```text
TFM-Sintetizador-Granular-Neuronal/
├── README.md
├── requirements.txt
├── pyproject.toml
├── notebooks/
│   ├── 00_original_colab.ipynb
│   └── 01_demo_resultados.ipynb
├── src/tfm_granular/
│   ├── setup/          # instalación y descargas
│   ├── data/           # datasets y utilidades de audio
│   ├── models/         # encoder, decoder, RNN, discriminador, VAE-RNN-GAN
│   ├── training/       # losses, LightningModule, callbacks y factories
│   ├── inference/      # reconstrucción, codebook y síntesis
│   └── evaluation/     # plots, curvas y métricas
├── experiments/        # configuraciones de experimentos
├── audios/             # muestras originales y reconstruidas
├── figures/            # curvas, espectrogramas y figuras de memoria
├── checkpoints/        # checkpoints locales o enlaces externos
├── docs/               # documentación técnica
└── scripts/            # scripts de entrenamiento/exportación
```

---

## 3. Instalación local

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

En Linux/Mac:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

---

## 4. Uso en Colab

El proyecto también puede usarse en Colab sin que el código dependa de Google Drive:

```python
!git clone https://github.com/USUARIO/TFM-Sintetizador-Granular-Neuronal.git
%cd TFM-Sintetizador-Granular-Neuronal
!pip install -r requirements.txt
!pip install -e .
```

Google Drive puede montarse solo para datasets/checkpoints pesados, pero las rutas principales del código son relativas al repositorio.

---

## 5. Ejecución de experimentos

Ejemplo:

```bash
python scripts/run_experiment.py --experiment A_RECON_BASE
```

Experimentos principales:

- `A_RECON_BASE`: reconstrucción básica con señales artificiales.
- `B_VAE_RNN_SUAVE`: VAE + RNN sobre NSynth filtrado.
- `C_SYNTH_PRETRAIN`: preentrenamiento sintético del modelo completo.
- `C_NSYNTH_FINETUNE`: fine-tuning sobre NSynth tras preentrenamiento.

---

## 6. Muestras de audio

La carpeta `audios/` está organizada para comparar señales originales y reconstrucciones:

```text
audios/
├── exp1_artificial/
├── exp2_nsynth/
├── exp3_artificial_pretrain/
└── exp3_nsynth_finetune/
```

Recomendación para la memoria y defensa:

- usar audios cortos, de 2 a 5 segundos;
- incluir original y reconstrucción;
- mantener nombres claros;
- enlazar esta carpeta desde la memoria o presentación.

---

## 7. Figuras

La carpeta `figures/` contiene curvas de entrenamiento y espectrogramas. Se recomienda incluir:

- `training_curves_exp1.png`
- `training_curves_exp2.png`
- `training_curves_exp3_pretrain.png`
- `training_curves_exp3_finetune.png`
- espectrogramas comparativos original/reconstrucción.

---

## 8. Checkpoints y datasets

Los datasets completos y checkpoints pesados no se incluyen directamente en el repositorio. Si es necesario, deben enlazarse desde Google Drive u otro almacenamiento externo.

Este repositorio busca que el código sea independiente de Google Drive. Drive puede seguir usándose como almacenamiento externo, no como dependencia estructural.

---

## 9. Notebooks

- `00_original_colab.ipynb`: notebook original conservado como histórico.
- `01_demo_resultados.ipynb`: notebook limpio para cargar resultados, reproducir audios y mostrar figuras.

---

## 10. Frase para la memoria

> Aunque el desarrollo experimental inicial se realizó en Google Colab, el código final se reorganizó en una estructura modular de Python, separando la arquitectura del modelo, la carga de datos, las funciones de pérdida, el entrenamiento, la inferencia y la evaluación. Esta organización facilita la reproducibilidad de los experimentos y permite reutilizar los componentes del sistema en futuras ampliaciones.
