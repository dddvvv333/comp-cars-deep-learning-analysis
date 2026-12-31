# CompCars Deep Learning Analysis

[English](README.md)

**Autor:** Diego Andrés Vega Acuña  
**Profesor guía:** Carlos Navarro Clavería  
**Enlaces:** [Memoria (PDF)](https://repositorio.uchile.cl/handle/2250/217219) | [Resultados completos (Google Drive)](https://drive.google.com/drive/folders/1vyW0RBDckrKWssJSF6BOcy0NadqpxOMF?usp=sharing)

Repositorio de investigación de la memoria para optar al título de Ingeniero Civil Eléctrico (Universidad de Chile, 2026), enfocado en la identificación no supervisada de modelos de vehículos mediante representaciones profundas (*embeddings*) y técnicas de agrupamiento (*clustering*).

**Título de la memoria:**  
*Detección de modelos y tipos de vehículos fraudulentos en autopistas mediante aprendizaje profundo no supervisado.*

---

## Contexto de investigación

Este proyecto estudia si la estructura semántica de los *embeddings* profundos, extraídos de modelos de visión pura y multimodales ajustados finamente (*fine-tuned*), es lo suficientemente robusta y discriminativa para identificar modelos de vehículos (vistos o no vistos previamente) mediante técnicas de agrupamiento, sin utilizar métodos de clasificación tradicionales.

**Planteamiento del problema:**
- En escenarios reales, como la vigilancia de autopistas, es común que aparezcan modelos de vehículos no vistos previamente.
- La disponibilidad de datos etiquetados es limitada y presenta una distribución de cola larga (*long-tail*).
- Los métodos de clasificación tradicionales dependen de grandes conjuntos de datos etiquetados y de que las clases a identificar estén presentes en el conjunto de entrenamiento (*closed-set*).

**Hipótesis de trabajo:**  
La combinación de representaciones profundas multimodales (visión y texto, basadas en *Transformers*) optimizadas mediante *Metric Learning* y técnicas de *clustering* no supervisado (con auto-exploración de hiperparámetros) resulta en *embeddings* con mayor calidad discriminativa y robustez de generalización (*Zero-Shot* / *Few-Shot*) que las representaciones generadas por modelos unimodales (visión pura), lo que permite alcanzar una mayor pureza de agrupamiento de modelos de vehículos (vistos y no vistos).

**Objetivo general:**  
Desarrollar, implementar y evaluar un sistema basado en representaciones profundas y técnicas de agrupamiento no supervisado para la identificación efectiva de modelos de vehículos en escenarios con datos limitados y modelos no vistos previamente.

**Objetivos específicos:**
- Investigar, seleccionar y comparar diversas arquitecturas de redes neuronales (CNN, *Vision Transformers* y modelos de visión-lenguaje) para la generación de representaciones profundas de vehículos.
- Implementar un proceso de ajuste fino supervisado con datos especializados para optimizar la calidad de los *embeddings*.
- Comparar diversas técnicas de agrupamiento no supervisado para agrupar e identificar modelos de vehículos a partir de dichas representaciones.
- Proponer e implementar un sistema de clasificación no supervisada de modelos de vehículos.
- Analizar la efectividad del sistema en términos de pureza de los *clusters* y de su capacidad de generalización ante modelos no vistos previamente.

---

## Infraestructura Cloud (GCP) y Stack Tecnológico

Los experimentos computacionalmente costosos se ejecutaron en **Google Cloud Platform (GCP)**, en dos instancias de máquinas virtuales: una con GPU para el *fine-tuning* de los modelos profundos y otra con una CPU de alto rendimiento para el análisis de los *embeddings* (reducción de dimensionalidad y *clustering*).

| Instancia en GCP | CPU | Memoria RAM | GPU | Almacenamiento | Rol en el pipeline |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **GPU-VM** | `n1-standard-4` (4 vCPUs) | 15 GB | NVIDIA Tesla T4 (16 GB VRAM) | 100 GB SSD | **Etapa 1:** *fine-tuning* supervisado y multimodal (AMP, muestreo P × K) y exportación de *embeddings* y metadatos de partición (`labels.npy`, `split_metadata.json`). |
| **CPU-VM** | `c4-standard-16` (16 vCPUs) | 60 GB | N/A | 100 GB SSD | **Etapa 2:** reducción de dimensionalidad (PCA incremental, t-SNE, UMAP) y optimización de *clustering* con Optuna de forma independiente (sin GPU ni reconstruir DataLoaders). |

**Herramientas principales:**
- **Deep Learning y ML:** PyTorch (con *Automatic Mixed Precision*, `AMP` y `GradScaler`), `pytorch-metric-learning`, Scikit-learn, UMAP-learn.
- **Optimización de hiperparámetros:** Optuna (muestreador bayesiano *Tree-structured Parzen Estimator*, `TPE`, y *Median Pruning*).
- **Gestión de entorno y datos:** Python 3.12+, `uv` (gestor de paquetes escrito en Rust), Pandas, JSON y CSV.
- **Control de versiones:** Git y GitHub.

---

## Resumen metodológico

El flujo de trabajo, modular y orientado a objetos, se organiza en cuatro etapas secuenciales:
1. **Etapa 0:** Estrategia de datos, manejo de la distribución *long-tail* y preprocesamiento con aumento de datos estocástico.
2. **Etapa 1:** *Fine-tuning* supervisado (Clasificación vs. *Metric Learning* en visión pura; ajuste por capas y fases en CLIP).
3. **Etapa 2:** Optimización de la reducción de dimensionalidad del espacio latente.
4. **Etapa 3:** Agrupamiento no supervisado (*clustering*) sin conocer el número de clases a priori, y evaluación.

### Estrategia de datos (Dataset CompCars)

El módulo `DataFrameMaker` transforma el dataset *Comprehensive Cars* (CompCars) en un archivo CSV maestro que filtra exclusivamente las vistas **frontal (`Front`)** y **trasera (`Rear`)**:
- **Definición de clases:** combinación de `marca + modelo + año de lanzamiento` (ej. `Audi_A4_2010` vs. `Audi_A4_2015`).
- **Manejo del desbalance *long-tail*:** un umbral `min_images` divide los datos en **Clases Regulares** (≥ `min_images`, usadas para entrenamiento, validación y prueba) y **Clases *One-Shot*** (< `min_images`, excluidas del entrenamiento y reservadas para evaluar la generalización ante modelos no vistos).
- **Intersección multi-vista (`Both`):** el universo de clases con ambas vistas suma 3,598 clases y 31,073 imágenes; en esta configuración, el umbral `min_images` debe cumplirse simultáneamente en ambas perspectivas. Con `min_images = 8` se obtienen 359 clases regulares y 3,239 clases *One-Shot*.
- **Aumento de datos:** rotaciones, traslaciones, *Random Horizontal Flip*, *Color Jitter*, *Gaussian Blur*, conversión a escala de grises (replicada en 3 canales para mantener compatibilidad con los pesos preentrenados) y *Random Erasing*.

### Aprendizaje de representaciones

Se evalúan tres familias de arquitecturas partiendo de pesos preentrenados:
- **CNN:** ResNet50 y ResNet101 (D = 2048).
- **Vision Transformers:** ViT-B/32 y ViT-B/16 (D = 768).
- **Multimodal (visión-lenguaje):** CLIP ViT-B/32 (D = 512).

En los modelos de visión pura se contrasta la pérdida **Cross-Entropy** frente a cinco funciones de **Metric Learning** (con muestreo P × K mediante un *wrapper* de `MPerClassSampler`): *Contrastive Loss*, *Triplet Loss*, *NT-Xent*, *ArcFace* y *Multi-Similarity Loss*.

Para **CLIP** se diseñó una estrategia de entrenamiento **asimétrica y secuencial por fases**:
- Durante el **entrenamiento** se usan descripciones textuales completas (*"The front view image of a Skoda Haorui vehicle from 2012 type sedan"*).
- Durante la **validación y prueba** se ocultan el modelo y el año (*"The front view image of a Skoda vehicle type sedan"*), simulando el escenario real en que el sistema desconoce el modelo exacto.
- Se aplica descongelamiento progresivo por capas y ajuste en dos fases (**Fase 1: Refinamiento Visual → Fase 2: Adaptación Textual**).

El *pipeline* de entrenamiento incluye *Weight Decay* diferenciado (excluyendo sesgos y capas de normalización), precisión mixta (AMP), *Gradient Clipping*, *WarmUp* y *Early Stopping*.

### Reducción de dimensionalidad y clustering

Las proyecciones con **PCA Incremental**, **t-SNE** y **UMAP** se optimizan con **Optuna** (50 *trials* por algoritmo). Para t-SNE y UMAP se maximiza una función compuesta por *Silhouette Score* normalizado (70%) y *Trustworthiness* (30%); para PCA se maximiza solo el *Silhouette Score*.

El agrupamiento descarta algoritmos que exigen fijar el número de clases k a priori (como K-Means) y evalúa, con **250 *trials* de Optuna por algoritmo**:
- **Basados en densidad:** DBSCAN, HDBSCAN y OPTICS.
- **Jerárquico:** Agglomerative Clustering.

La función objetivo del *clustering* combina métricas internas y externas: 0.35 · *Silhouette* + 0.25 · *Calinski-Harabasz* (ambas normalizadas) + 0.25 · ARI + 0.15 · NMI. Es decir, durante la optimización se usan las etiquetas disponibles (40% del puntaje) para guiar la búsqueda, y se descartan configuraciones degeneradas (por ejemplo, ruido > 40% o menos de 2 *clusters*).

---

## Estudios experimentales

| Estudio | Pregunta de investigación | Variables principales |
| :--- | :--- | :--- |
| **Experimento 1: Línea base unimodal** | ¿Qué arquitectura de visión pura (CNN vs. Transformer) y qué paradigma de aprendizaje generan el mejor espacio latente? | Arquitectura (ResNet50 vs. ViT-B/32), objetivo (Clasificación vs. 5 pérdidas de *Metric Learning*), vistas (`Front` vs. `Front + Rear`), con `min_images = 8`. |
| **Experimento 2: Adaptación de CLIP** | ¿Cuánta plasticidad requiere cada codificador y cuál es el orden de fases más eficaz para adaptar CLIP al dominio vehicular? | Descongelamiento progresivo (1 a 12 capas en `Image Encoder` y `Text Encoder`), orden de fases (*Visión → Texto* vs. *Texto → Visión*). |
| **Experimento 3: Sensibilidad al volumen de datos** | ¿Qué tan robusto es CLIP ante la escasez de ejemplos por clase? | Umbral `min_images` ∈ {4, 6, 8, 10, 12}. |
| **Experimento 4: Escalabilidad y generalización** | ¿Mejora el agrupamiento al escalar la arquitectura y cómo responde el sistema ante clases nunca vistas (*Open-Set*)? | Escalado (ResNet101, ViT-B/16); inyección progresiva (0%, 25%, 50%, 75%, 100%) de las 3,239 clases *One-Shot*. |

---

## Resultados principales

1. **Metric Learning y fusión multi-vista (Exp. 1):** en promedio, *Metric Learning* superó a la clasificación con *Cross-Entropy* en ARI (0.22 vs. 0.17) y en porcentaje de clústeres puros (48.1% vs. 42.0%), generando del orden de 125–130 clústeres puros frente a 10–15 en clasificación. **Multi-Similarity** y **NT-Xent** lideraron en Recall@k y ARI; *ArcFace* obtuvo el mayor porcentaje de clústeres puros pero un ARI muy bajo, por sobre-fragmentación del espacio latente; *Triplet Loss* tuvo el rendimiento más pobre. Combinar las vistas frontal y trasera (`Front + Rear`) elevó el ARI promedio de 0.07 a 0.38. **ResNet50** superó a **ViT-B/32** (ARI promedio 0.2605 vs. 0.1718) con menor tiempo de entrenamiento promedio (88.8 vs. 97.0 min). La mejor línea base unimodal fue ResNet50 + Multi-Similarity con vistas `Front + Rear`.
2. **Adaptación de CLIP (Exp. 2):** el ajuste del codificador visual fue el principal motor del rendimiento, mientras que el codificador textual cumplió un rol complementario en la estructuración global del espacio latente. Según la métrica de éxito definida, se fijó el descongelamiento de **12 capas del `Image Encoder` y 9 capas del `Text Encoder`**. La secuencia **Visión → Texto** superó al orden inverso en Recall, ARI, pureza y número de clases solapadas, con tiempos de cómputo similares.
3. **Sensibilidad al volumen de datos (Exp. 3):** incluso con `min_images = 4`, el ajuste fino de CLIP superó claramente al modelo *baseline* sin ajustar. El rendimiento creció con el volumen de datos, alcanzando un **ARI de 0.86** con 12 imágenes por clase. Se identificó `min_images = 8` como punto de equilibrio entre el esfuerzo de recolección de datos y la calidad del agrupamiento; para el Exp. 4 se usaron 10 imágenes por clase para maximizar el rendimiento.
4. **Escalabilidad y generalización (Exp. 4):**
   - **Escalado de arquitectura:** pasar de ResNet50 a ResNet101 no mejoró el rendimiento, lo que sugiere saturación de capacidad en la CNN. En cambio, pasar de **ViT-B/32 a ViT-B/16** (parches de 16 × 16 píxeles) elevó el ARI de ~0.66 a ~0.86 y redujo los clústeres mixtos, presumiblemente por capturar detalles finos como faros o logotipos. ViT-B/16 lideró en ARI entre las arquitecturas evaluadas; CLIP-ViT-B/32 se mantuvo sin escalar.
   - **Generalización *Open-Set*:** se evaluaron los tres mejores modelos (CLIP-ViT-B/32, ViT-B/16 con *Contrastive Loss* y ResNet50 con *Multi-Similarity*). Sobre las 359 clases regulares (`Ratio 0.0`), **CLIP-ViT-B/32** alcanzó un **89.0% de pureza de clústeres**, frente a 79.4% de ViT-B/16 y 69.9% de ResNet50. Al inyectar el 100% de las 3,239 clases *One-Shot* (3,598 clases en total, `Ratio 1.0`), **CLIP** mantuvo la mayor pureza (**38.8%**, con **770 clústeres puros**), seguido por ViT-B/16 (35.8%, 681 clústeres puros) y ResNet50 (23.7%, 401 clústeres puros).

### Relevancia e impacto práctico

Los resultados indican que es posible identificar modelos de vehículos de forma no supervisada a partir de representaciones profundas, incluso ante modelos no incluidos en el ajuste fino. Esto tiene implicancias directas para la detección de anomalías y fraude en autopistas, al permitir detectar modelos desconocidos o poco representados sin necesidad de reentrenar la red ante cada nuevo modelo.

---

## Estructura del repositorio

- [`src/`](src): Módulos centrales orientados a objetos (`config`, `data`, `models`, `clustering`, `evaluation`, `hpo`, `pipeline`, `reporting`, `utils` — incluyendo `logging.py` y `gcs.py`).
- [`scripts/`](scripts): Scripts ejecutables para Etapa 1 (entrenamiento/extracción), Etapa 2 (*clustering*), HPO (`hpo.py`), ablación de *prompts*, extracción (`JSON → CSV`), análisis estadístico, visualización y operaciones GCP (`scripts/cloud/`).
- [`configs/`](configs): Archivos YAML separados por etapa: `configs/training/*.yaml` (entrenamiento, SSL, Re-ID y extracción en GPU), `configs/hpo/*.yaml` (13 configuraciones declarativas de exploración Optuna) y `configs/clustering.yaml` (reducción y *clustering* en CPU).
- [`app/`](app): Explorador interactivo en Streamlit (`app/explorer.py`) para *leaderboards*, gráficos de clústeres 2-D/3-D y recuperación CBIR.
- [`Dockerfile`](Dockerfile), [`docker-compose.yml`](docker-compose.yml) y [`docker/`](docker): Imágenes multi-target (`gpu`, `cpu`, `dev`) con *entrypoint* compatible con GCS.
- [`infra/terraform/`](infra/terraform): Infraestructura modular en Terraform para GCP (APIs, VPC/NAT, GCS, Artifact Registry, IAM, VMs GCE GPU/CPU con *presets* `gpu_profile`, servidor MLflow opcional en Cloud Run, Vertex AI Workbench y TensorBoard).
- [`tests/`](tests): Pruebas unitarias y de integración.
- [`pyproject.toml`](pyproject.toml) y [`uv.lock`](uv.lock): Definición del proyecto y bloqueo de dependencias con `uv`.

Las carpetas `results/`, `dataset/image/` y `.venv/` no se versionan; los resultados completos están disponibles en [Google Drive](https://drive.google.com/drive/folders/1V83e9XZ7O_Hcy8RAhOQ6QsEIfco-g_Xv).

---

## Configuración reproducible

**Requisitos:**
- Python 3.12+
- [`uv`](https://github.com/astral-sh/uv)

**Instalación del entorno:**

```bash
# Núcleo + Etapa 2 (sin PyTorch)
uv sync --extra manifold --extra tracking

# Etapa 1 (entrenamiento GPU, SSL, Re-ID, híbridos, LoRA)
uv sync --extra train --extra tracking

# Entorno local completo (incluyendo explorador Streamlit)
uv sync --extra train --extra manifold --extra tracking --extra explorer
```

**Flujo de ejecución principal:**

```bash
# 1) Etapa 1 — Ajuste fino supervisado / multimodal y exportación de embeddings (GPU-VM)
uv run scripts/pipeline/finetuning.py --config configs/training/clip.yaml

# 2) Etapa 2 — Reducción de dimensionalidad y clustering con Optuna (CPU-VM)
uv run scripts/pipeline/embeddings.py --config configs/clustering.yaml

# Logging estructurado (JSON compatible con GCP Cloud Logging + archivo opcional)
uv run scripts/pipeline/finetuning.py --config configs/training/clip.yaml \
  --log-level INFO --log-format json --log-file logs/train.log

# 3) Extracción tabular de resultados (JSON a CSV)
uv run scripts/extraction/extract_vision_results.py
uv run scripts/extraction/extract_clip_layers_results.py

# 4) Análisis estadístico y generación de gráficos
uv run scripts/analysis/analyze_vision_models.py
uv run scripts/analysis/analyze_clip_layers.py
uv run scripts/visualization/visualize_vision_models.py
uv run scripts/visualization/visualize_clip_layers.py
```

**Logging estructurado y métricas ML (`src.utils.logging`):**
- Logging basado únicamente en la biblioteca estándar con formato de consola legible y JSON-lines compatible con GCP Cloud Logging (`timestamp`, `severity`, `message`, `logger`, `module`, `line`, contexto y extras), más *sink* opcional de MLflow (extra `tracking`).
- Configurable por flags CLI (`--log-level`, `--log-format console|json`, `--log-file`) o variables de entorno (`LOG_LEVEL`, `LOG_FORMAT`, `LOG_FILE`).
- Cada ejecución de Etapa 1 y Etapa 2 guarda automáticamente `run.log` (texto legible), `events.jsonl` (eventos estructurados con contexto `stage`/`experiment`) y `metrics.jsonl` (hiperparámetros, métricas por época/clustering y resumen).

**Ejecución con Docker (`v4.0.0`):**

```bash
# Construir imágenes para Etapa 1 (GPU: train+tracking) y Etapa 2 (CPU: sin PyTorch, manifold+tracking)
docker build --target gpu -t compcars-gpu:4.0.0 .
docker build --target cpu -t compcars-cpu:4.0.0 .

# Ejecutar localmente con Docker Compose
docker compose up stage1-gpu
docker compose up stage2-cpu
docker compose --profile test run --rm dev-test
```

El *entrypoint* (`docker/entrypoint.sh`) soporta los subcomandos `stage1`, `stage2` y `hpo`, además de sincronización opcional con `GCS_DATA_URI` / `GCS_OUTPUT_URI` mediante `python -m src.utils.gcs` (se omite automáticamente cuando Vertex AI monta buckets bajo `/gcs/`).

**Infraestructura GCP con Terraform y Vertex AI (`v4.0.0`):**

La configuración modular en [`infra/terraform/`](infra/terraform/README.md) aprovisiona VPC/NAT + SSH solo vía IAP, buckets GCS (`data`, `artifacts`, `vertex-staging`), Artifact Registry, IAM con privilegio mínimo, VMs GCE Spot con *toggles* (GPU con *presets* `gpu_profile` `t4`, `l4`, `a100_40gb`, `a100_80gb`, `custom` + CPU `c4-standard-16` con `hyperdisk-balanced`), servidor MLflow opcional en Cloud Run (`enable_mlflow_server = false` por defecto) y Vertex AI TensorBoard + Workbench opcional.

```bash
# Aprovisionar infraestructura
cd infra/terraform
cp terraform.tfvars.example terraform.tfvars
terraform init && terraform plan -out=tfplan && terraform apply tfplan

# Construir y subir imágenes a Artifact Registry
cd ../..
GCP_PROJECT_ID=tu-proyecto ./scripts/cloud/build_and_push.sh --target all --tag 4.0.0

# Simular (dry-run) un CustomJob de Vertex AI
python scripts/cloud/submit_vertex_job.py \
  --stage stage1 \
  --gpu-profile l4 \
  --project tu-proyecto \
  --region us-central1 \
  --image-uri us-central1-docker.pkg.dev/tu-proyecto/compcars-dev-docker/compcars-gpu:4.0.0 \
  --data-bucket compcars-dev-tu-proyecto-data \
  --artifacts-bucket compcars-dev-tu-proyecto-artifacts \
  --spot --dry-run

# Simular (dry-run) un pipeline de 2 etapas en Vertex AI (Etapa 1 GPU -> Etapa 2 CPU)
compcars-pipeline \
  --project tu-proyecto \
  --region us-central1 \
  --gpu-profile l4 \
  --gpu-image-uri us-central1-docker.pkg.dev/tu-proyecto/compcars-dev-docker/compcars-gpu:4.0.0 \
  --cpu-image-uri us-central1-docker.pkg.dev/tu-proyecto/compcars-dev-docker/compcars-cpu:4.0.0 \
  --data-bucket compcars-dev-tu-proyecto-data \
  --artifacts-bucket compcars-dev-tu-proyecto-artifacts \
  --dry-run
```

**Puntos de entrada CLI y explorador (`v4.0.0`):**

- `compcars-train` — Etapa 1 (GPU): *fine-tuning*, SSL (SimCLR/BYOL/DINO), Re-ID (BNNeck/GeM/CenterLoss), arquitecturas híbridas CNN+Transformer, LoRA/PEFT y CLIP/SigLIP/SigLIP2 conjunto.
- `compcars-cluster` — Etapa 2 (CPU, sin PyTorch): reducción (`none`, `pca`, `tsne`, `umap`, `densmap`, `spectral`, `pacmap`, `trimap` diferido), *clustering* (`finch`, `louvain`, `leiden`, `dbscan`, `hdbscan`, `optics`, `agglomerative`) y benchmark CBIR.
- `compcars-hpo` — exploración Optuna declarativa vía YAML (`configs/hpo/*.yaml`) con soporte MLflow.
- `compcars-report` — subcomandos `summarize`, `query`, `query-image` e `invariance-probe`.
- `compcars-vertex` / `compcars-pipeline` / `compcars-gcs` — especificaciones Vertex AI (`--gpu-profile {t4,l4,a100}`, `--stage hpo`, `--mlflow-tracking-uri`, `--override`) y sincronización GCS.
- `streamlit run app/explorer.py` — explorador interactivo de *leaderboard*, gráficos de clústeres 2-D/3-D con Plotly y búsqueda por similitud con miniaturas.

**Ejecución de pruebas:**

```bash
uv run pytest tests/
```

---

## Limitaciones y trabajo futuro

**Limitaciones:**
- Los experimentos se basan en CompCars, cuyas imágenes provienen de Internet y pueden diferir de las capturadas por cámaras fijas en pórticos de autopistas.
- La optimización de hiperparámetros del *clustering* utiliza las etiquetas reales (ARI y NMI) como parte de su función objetivo, y las etapas de reducción y *clustering* requieren búsquedas con Optuna para cada conjunto de *embeddings*.

**Implementado en `v4.0.0` (antiguas líneas de trabajo futuro):**
- **Aprendizaje auto-supervisado (*Self-Supervised Learning*):** preentrenamiento SimCLR/BYOL/DINO en imágenes sin etiquetar con transferencia *warm-start* (`src/models/ssl_model.py`).
- **Sistemas de recuperación (*Content-Based Image Retrieval*):** benchmark CBIR forense sin PyTorch (Recall@K, Precision@K, mAP, mAP@R, MRR, NDCG@K, CMC, ROC-AUC/EER/TAR@FAR, alpha-QE, re-ranking k-recíproco) y `compcars-report query-image`.
- **Re-identificación a nivel de instancia e invarianza:** `BNNeckHead`, `GeM2d`, `PartStripePool`, `CenterLoss`, granularidad `vehicle_id` y `compcars-report invariance-probe`.
- **Ingeniería de etiquetas textuales (*Prompt Engineering*):** *presets* estructurados, metadatos tabulares, ensamble de texto y `scripts/evaluation/prompt_ablation.py`.
- **Nuevos algoritmos de reducción y *clustering*:** `densmap`, `spectral`, `pacmap`, `trimap` diferido, `finch` libre de parámetros y `louvain`/`leiden` (`igraph`/`leidenalg`) con métricas de topología.
- **Arquitecturas híbridas CNN-Transformer:** fábrica unificada (`src/models/backbone_factory.py`), `maxvit_t`, `coatnet_0` y modelo dual-branch ConvNeXt+DINOv2 (`src/models/hybrid_model.py`).

---

## Citación

Si utilizas este código o los hallazgos en tu investigación, por favor cita la memoria de título y el dataset CompCars:

```text
Diego Andrés Vega Acuña.
Detección de modelos y tipos de vehículos fraudulentos en autopistas mediante aprendizaje profundo no supervisado.
Memoria para optar al título de Ingeniero Civil Eléctrico, Departamento de Ingeniería Eléctrica, Facultad de Ciencias Físicas y Matemáticas, Universidad de Chile, 2026.
```

```text
Linjie Yang, Ping Luo, Chen Change Loy, Xiaoou Tang.
A Large-Scale Car Dataset for Fine-Grained Categorization and Verification.
Proceedings of IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 2015.
```

---

## Declaración de uso del dataset CompCars

Este repositorio utiliza el dataset CompCars bajo sus restricciones publicadas para investigación no comercial:

```text
The CompCars database is available for non-commercial research purposes only. All images of the CompCars database are obtained from the Internet which are not property of MMLAB, The Chinese University of Hong Kong. The MMLAB is not responsible for the content nor the meaning of these images. You agree not to reproduce, duplicate, copy, sell, trade, resell or exploit for any commercial purposes, any portion of the images and any portion of derived data. You agree not to further copy, publish or distribute any portion of the CompCars database. Except, for internal use at a single site within the same organization it is allowed to make copies of the database.
```

---

## Licencia

Este repositorio está licenciado bajo Creative Commons Attribution-NonCommercial-NoDerivs 3.0 Chile. Ver [LICENSE](LICENSE).
