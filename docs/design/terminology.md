# Capstone Terminology

Start with the [project overview](overview.md) for the store problem and the [architecture diagrams](design.md) for how the components fit together. This glossary explains the terms used in the proposal, configs, and experiment reports.

## Retail and datasets

| Term | Meaning in this project |
| --- | --- |
| **SKU (Stock Keeping Unit)** | A store’s identifier for a specific sellable product variant. A 250 g pack and a 500 g pack can have different SKUs even with the same brand and flavor. A barcode can help verify identity. |
| **Facing / visible count** | A package face visible from the camera’s viewpoint. Three visible packs tell us what the scan can see. Product behind those packs or in the backroom is accounted for separately. |
| **Taxonomy** | The set of labels and what they mean. SKU-110K uses the one-class detection label `product = 0` here. RPC uses 200 recognition categories, mapped to `0–199`. The store has its own product catalog. |
| **SKU-110K** | A dense shelf-image dataset with boxes around products. We use it to teach a detector where packages are on crowded shelves. |
| **RPC (Retail Product Checkout)** | A dataset with clean product reference images and cluttered checkout scenes. We use its 200 categories to benchmark crop classification and catalog retrieval. |
| **Custom shelf evaluation set** | Permissioned Indian retail shelf photos and pan videos with human labels. Holding out capture sessions helps measure performance on genuinely new shelf scenes. |
| **Annotation / ground truth** | A human-checked box, product label, or count used as a reference. In experiment `I1`, comparing ground-truth crops with detector crops helps show how imperfect box placement affects recognition. |
| **Train, validation, and test splits** | Train fits models and builds the RPC reference index. Validation selects models and thresholds. Test measures the final choices on held-out examples. Mixing test examples into training or the index causes **data leakage**. |
| **Domain shift** | A change between the data a model learns from and encounters later. A clean RPC package image differs from a small, partly hidden product on a crowded Indian shelf. |

## Detection, recognition, and tracking

| Term | Meaning in this project |
| --- | --- |
| **YOLO (You Only Look Once)** | A family of object detectors. It takes a shelf image and predicts package locations and confidence scores. CP1 fine-tuned YOLO11n. The full experiment plan compares additional detectors and resolutions. |
| **Bounding box / crop** | A box is a rectangle around an object. A crop is the image region cut out using that box. Detection finds the box and recognition examines the crop. |
| **Confidence threshold** | The minimum detection score required to keep a predicted box. Lowering it may recover missed products and pick up more false or duplicate boxes. |
| **IoU (Intersection over Union)** | The overlap area of two boxes divided by their combined area. An IoU of 1 means perfect overlap. Evaluation uses it to match predictions to labels. NMS uses overlap to decide which predictions to suppress. |
| **NMS (Non-Maximum Suppression)** | A post-processing method that keeps strong detections and suppresses overlapping duplicates where applicable. On a dense shelf, nearby physical products can overlap in the image, so the suppression setting affects counts. |
| **ResNet-50** | The planned supervised recognition baseline. It learns to classify a crop into one of the known RPC categories. |
| **CLIP, DINOv2, and SigLIP 2** | Pretrained encoders in the experiment plan. They turn a crop into image features that can be compared with known references. CLIP and SigLIP 2 also connect images with text. DINOv2 learns visual features from images. |
| **Embedding / cosine similarity** | An embedding is a vector of numbers that describes an image. Cosine similarity compares the direction of two vectors. In retrieval, a high score suggests similar model features. Thresholds still need calibration with real examples. |
| **FAISS (Facebook AI Similarity Search)** | A library for searching vectors. The project indexes reference images and looks up the closest matches to a crop. RPC benchmark and store reference indexes are separate. |
| **Open-set recognition / unknown rejection** | Recognizing familiar items while allowing an **unknown** result for unfamiliar ones. The project plans to use the best similarity score and the gap between the top two candidate scores to make that decision. |
| **ByteTrack / BoT-SORT** | Planned trackers that associate detections across video frames. A pack visible in five consecutive frames should normally contribute one pack to the video count. |

## Evaluation and experiment records

| Term | Meaning in this project |
| --- | --- |
| **Precision / recall** | Precision asks “Of the detections we kept, how many were correct?” Recall asks “Of the labeled products, how many did we find?” |
| **AP / mAP (Average Precision / mean Average Precision)** | AP summarizes the precision–recall curve for a class under a defined box-matching rule. mAP averages AP across classes. With one detection class, `mAP@50` is the product class’s AP at IoU 0.50. `mAP@50:95` also averages across IoU thresholds from 0.50 to 0.95 in steps of 0.05, so tighter box fits matter. |
| **MAE (Mean Absolute Error)** | The average absolute difference between predicted and labeled counts. If a photo has 8 labeled packs and the model counts 5, the absolute error is 3 packs. Lower is better. |
| **RMSE / signed bias** | RMSE penalizes large counting misses more strongly than MAE. Signed bias averages predicted count minus labeled count. A positive value shows an overall tendency to overcount. |
| **Top-1, Top-5, and Recall@K** | Top-1 and Top-5 measure whether the correct label is first or appears among the five highest-ranked labels. Recall@K measures how much of the relevant result set is retrieved in the first K results, according to the benchmark’s definition. |
| **Macro-F1** | The average of per-class F1 scores, which combine precision and recall. Each class counts equally, so frequent categories cannot dominate the result. |
| **AUROC / OSCR (Open Set Classification Rate)** | AUROC measures how well a score separates known and unknown items across thresholds. The OSCR curve relates correct classification of known items to false acceptance of unknown items, so it checks identification and rejection together. |
| **Baseline / ablation** | A baseline is the reference model or workflow. An ablation changes one factor at a time, such as detector resolution or retrieval encoder, to measure its effect. |
| **Run manifest / MLflow** | The manifest records experiment settings, results, and artifact references. MLflow is the planned local experiment tracker for runs and trace data. |
| **Experiment IDs** | `D1–D4` cover detection, `R1–R7` recognition, `I1–I2` integrated tests, `M1` inventory, `B1` read-only BI, and `G1–G5` the agent and workflow comparison. Full definitions are in the [mentor’s experiment brief](Retail_Automation_Detailed_Project.pdf). |

**Why report mAP and MAE together?** In CP1, raising detection confidence from `0.15` to `0.25` moved `mAP@50` from 0.7663 to 0.7317 while count MAE fell from 60.2 to 23.3 packages per image. Both figures came from the preliminary validation subset. [CP1 run manifest](../../evals/manifests/cp1_yolo11n_subset.json) · [Goldman et al. paper](Goldman_Precise_Detection_in_Densely_Packed_Scenes_CVPR_2019_paper_ProsferAnoop.pdf)

## Training and runtime

| Term | Meaning in this project |
| --- | --- |
| **Kaggle** | Hosted notebooks and compute used to run experiments. The team trained CP1’s YOLO11n on a Kaggle T4 GPU. The planned store demo runs inference on a local workstation. |
| **Training / fine-tuning / inference** | Training adjusts a model’s weights using examples. Fine-tuning starts from an existing model and adapts it to the task. Inference runs the trained model on a new input. |
| **Weights / checkpoint / artifact** | Weights are the model’s learned numbers. A checkpoint saves weights at a training point and may include state for resuming. An artifact is any saved output used later, including a checkpoint, FAISS index, or threshold file. |
| **Hugging Face Hub / commit SHA** | The team’s private artifact registry. Pinning a commit SHA identifies the exact version of a file the application or evaluation should load. |
| **GPU / VRAM / GPU lock** | A GPU accelerates model computations. VRAM is its on-device memory. The project plans a shared lock so GPU workloads take turns within the 6 GB workstation budget. |
| **OpenCV YuNet / EXIF** | YuNet detects faces so OpenCV can blur them before saving sanitized media. EXIF is image metadata that can contain capture details or location and is stripped during sanitation. |
| **Ollama / Qwen3.5 4B** | Ollama serves the local model, `qwen3.5:4b`. The plan uses the same model for packaging-attribute drafts and business intelligence answers. The local GPU health CLI checks model residency. |
| **LLM / VLM / structured output** | A large language model handles tasks like interpreting questions. A vision-language model also accepts images. Structured JSON constrains the response to expected fields, with `null` allowed when a packaging detail is unreadable. |
| **FastAPI / Streamlit / Docker Compose** | FastAPI is the planned backend, Streamlit is the planned staff dashboard, and Compose coordinates the local app and database services. Ollama runs on the GPU host. |

## Inventory and approvals

| Term | Meaning in this project |
| --- | --- |
| **Observation / ledger** | An observation is a timestamped camera record with detected items and model versions. The inventory ledger records verified stock changes. Reconciliation uses the observation to decide whether to alert or ask for a recount. |
| **Shelf target / backroom stock / reconciliation** | The shelf target is how many units staff want on display. Backroom stock is recorded reserve inventory. Reconciliation compares a fresh, reliable visible count with the target and checks reserve stock to recommend a move. |
| **POS (Point of Sale) / confirmed sale** | POS is the checkout system. A confirmed sale creates an inventory deduction. The capstone can feed confirmed sales from fixtures or from a staff-confirmed checkout screen, depending on the [billing decision](../decisions/week5_billing_contract_freeze.md). |
| **Atomic transfer / idempotency key** | Atomic means the backroom debit and shelf credit succeed together or roll back together. An idempotency key identifies a request so a retry such as resubmitting a confirmed bill can avoid a second stock deduction. |
| **BI (Business Intelligence) / Workflow A** | Read-only tools answer inventory questions using store records with timestamps. Rule-based alerts and staff decisions form the baseline. |
| **LangGraph / Workflow B / human-in-the-loop** | LangGraph coordinates a stateful workflow. In Workflow B the agent investigates, proposes, and waits while a manager approves or rejects. In product onboarding, a manager verifies the model’s draft before it enters the store catalog. |
| **RBAC (Role-Based Access Control) / `bi_readonly`** | Permissions follow the person’s or service’s role. The planned restricted database role allows BI queries, while the backend checks manager authorization before approved actions. |
| **SQLite / PostgreSQL / SQLAlchemy / Alembic** | SQLite is the current local database setup. PostgreSQL is planned for the deployed demo. SQLAlchemy defines and queries the tables, while Alembic will version and apply schema changes. |

See the [submitted proposal](Team29_RetailCV_Capstone_Project_Proposal_v8.pdf) for the agreed scope and the [project tracker](../../PROJECT_STATE.md) for what has been delivered at each checkpoint.
