# PCB Defects Detection

A first version of a six-class PCB defect detector built with Ultralytics YOLO and Streamlit. The repository contains training and validation notebooks, dataset audits, a Python training pipeline, and a local app for image and webcam detection.

## Defect classes

`open`, `short`, `mouse_bite`, `spur`, `spurious_copper`, and `missing_hole`.

## Run the app

Install `uv` and run these commands from the repository root. The project uses Python 3.11, as specified in `.python-version`.

```powershell
uv sync --locked
uv run streamlit run streamlit_app.py
```

Open the local URL printed by Streamlit. The app has three views:

| View | What it does |
| --- | --- |
| Image detection | Upload a JPG, PNG, BMP, or WebP image and view the detected defects beside the original. |
| Webcam detection | Run live detection from camera 0 on the computer hosting Streamlit. Use **Start webcam** and **Stop webcam** to control the feed. |
| Train model | Run the existing download, validation, and YOLO26n training pipeline. |

The sidebar lets you select an available checkpoint and set the detection confidence threshold. Webcam access must be allowed by the operating system, and the camera must not be in use by another application.

### Model weights

Checkpoint files are **not included in Git**. To use detection after cloning, place a compatible checkpoint in `models/` using one of the filenames below. The app automatically selects `pcb-defects-yolo12n-50ep.pt` when it is present because it has the highest reported test mAP50–95.

| Checkpoint filename | Reported test mAP50–95 | Notes |
| --- | ---: | --- |
| `pcb-defects-yolo12n-50ep.pt` | **0.6083** | Default; highest reported mAP50–95. |
| `pcb-defects-yolo12n-100ep.pt` | 0.6062 | Highest reported recall. |
| `pcb-defects-yolo11n-50ep.pt` | 0.6039 | 50-epoch baseline. |
| `pcb-defects-yolo26n-100ep.pt` | 0.6026 | Fastest measured inference in the experiment. |
| `pcb-defects-yolo26n-50ep.pt` | 0.5971 | 50-epoch comparison. |

A fresh clone will not contain the checkpoint files. If no checkpoint is present, image and webcam detection will show a missing-model message; the training view remains available.

### Train a checkpoint in a notebook

The training notebooks in `notebooks/` are intended for Google Colab. For the app's default model, run `pcb_defects_yolo12n_50ep.ipynb`. The notebook downloads the dataset from its configured Google Drive link, trains YOLO12n, and saves the selected checkpoint as `best.pt` under the training run's `weights/` directory. Download that file from Colab and copy it to `models/pcb-defects-yolo12n-50ep.pt` in your local clone. Then start the Streamlit app using the commands above.

The other model notebooks follow the same pattern: copy their `best.pt` to the matching filename in the table above. The dataset link must be accessible, and a new training run may produce different metrics from the historical results below.

The metrics above come from a 2,233-image test split and are documented in the [experiment report](reports/experiments/yolo-nano-50-vs-100-epochs.md). The measured inference times were obtained in Colab and should not be used as device-independent speed estimates.

## Training pipeline

The **Train model** view calls `TrainPipeline` in `PCBDefects/pipeline/training_pipeline.py`. The pipeline downloads the dataset from the Google Drive URL configured in `PCBDefects/constant/training_pipeline/__init__.py`, checks that `train`, `valid`, `test`, and `data.yaml` exist, then trains YOLO26n at 640-pixel input size for 100 epochs. Its output is saved at `artifacts/model_trainer/best.pt` and appears in the app as **Newly trained model**.

Training can take several hours and needs enough compute and storage for the dataset and model. The download link must be accessible. The app pipeline keeps downloaded data and run outputs under `artifacts/`, which is ignored by Git. The end-to-end training path has not yet been verified in this app; the component tests use a mocked trainer.

## Dataset and evaluation status

The dataset audit counted 10,116 images and 28,200 bounding boxes. It found no genuine invalid boxes after allowing for conversion rounding, but it confirmed exact duplicates, augmented variants, and PCB source groups across the train, validation, and test splits. The reported model scores can therefore be optimistic for unseen PCB boards. Training again on the current split does not resolve that limitation.

A full source-grouped replacement split is still pending because board-level provenance for 6,066 DeepPCB and DSPCBSD images remains unresolved. The confirmed HRIPCB and TDD-PCB subset contains 4,050 images and could support an interim grouped experiment. See the [dataset integrity audit](reports/audits/pcb-dataset-integrity-observations.md) and [source provenance observation](reports/audits/grouped-v2-source-provenance-observation.md).

## Project layout

| Path | Contents |
| --- | --- |
| `streamlit_app.py`, `pcb_app_core.py` | Local detection app and inference helpers. |
| `PCBDefects/` | Data ingestion, validation, and model training pipeline. |
| `notebooks/` | Training, model validation, and dataset audit notebooks. |
| `reports/` | Experiment comparison and dataset audit findings. |
| `models/` | Local checkpoints; weight files are ignored by Git. |
| `results/` | Local experiment and audit outputs; ignored by Git. |

## Checks

```powershell
uv run python -m unittest discover -s PCBDefects/tests -v
uv run python -m unittest discover -s tests -v
```

These tests cover the pipeline components and app inference helpers. Test image upload and the live webcam on the computer running Streamlit; automated tests do not cover camera hardware.
