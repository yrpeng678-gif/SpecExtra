# Model checkpoints

Place the following files in this directory (or configure their paths in `.env`):

| File | Origin | Availability |
| --- | --- | --- |
| `doclayout_yolo_docstructbench_imgsz1024.pt` | DocLayout-YOLO upstream DocStructBench checkpoint | Automatically retrieved from the upstream [model repository](https://huggingface.co/juliozhao/DocLayout-YOLO-DocStructBench) if absent; a local copy is preferred when present. |
| `class.pt` | SpecExtra figure classifier | Required; not supplied in the source archive. Obtain from the authors. |
| `spectra_segmentation_best.pt` | SpecExtra subfigure segmentation | Required; not supplied in the source archive. Obtain from the authors. |

The third-party checkpoint from the original archive is not redistributed in this source package. Its SHA-256 was `9a2ee0220fe3d9ad31b47e1d9f1282f46959a54e4618fce9cffcc9715b8286e2`. For an exact reproduction, use the original verified checkpoint rather than assuming a later upstream download is identical. Check redistribution permissions before releasing any model. The `.gitignore` excludes weight files; distribute approved weights separately and link them here.

Do not load untrusted PyTorch checkpoints. Model versions, training parameters, and release URLs should be recorded by the authors before publication.
