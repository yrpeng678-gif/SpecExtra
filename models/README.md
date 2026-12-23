# Model Checkpoints

The model checkpoints used in SpecExtra are provided in this directory.

| Model | Checkpoint filename |
|---|---|
| PDF layout detector | `doclayout_yolo_docstructbench_imgsz1024.pt` |
| Figure classifier | `class.pt` |
| Spectrum segmentation | `spectra_segmentation_best.pt` |

The PDF layout detection model is obtained from the 
[juliozhao/DocLayout-YOLO-DocStructBench](https://huggingface.co/juliozhao/DocLayout-YOLO-DocStructBench)
repository on Hugging Face.

The figure classification and spectrum segmentation models
are provided for reproducing the SpecExtra workflow.

The checkpoint paths can be configured using the `.env`
file or command-line arguments.