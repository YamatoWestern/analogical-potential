# CLAUDE.md

Guidance for Claude Code (and humans) working in this repository.

## What this is

Research code for **"Analogical potential: learning from the differences between
differences"** (PhD thesis, Peerapan Laorchairangsi, Waseda University). It trains
neural networks to recognise **analogies** between objects — quadruples `(A, B, C, D)`
where "A is to B as C is to D". An analogy holds based on the objects' class labels,
but the labels are discarded once analogies are formed: this turns multi-class
classification into **binary** classification (is this quadruple an analogy or not?).
A side effect is that the network learns class-separating **embeddings** without ever
seeing class labels directly.

The default dataset is MNIST; the code also supports Fashion-MNIST, CIFAR-10, and text
(see `3_text_training.ipynb`) via pluggable `constructor`/`deconstructor` hooks.

## Layout

```
train_model.py              # MAIN entry point: build dataset+model, train/eval, export embeddings
evaluate_classification.py  # downstream object-recognition score (centroid-kNN / kNN / MLP) from embeddings
evaluate_embedding.py       # PCA / t-SNE visualisation of embeddings
analogymodel/
  model_analogy.py          # nn.Module models (see "Models" below) + analogy distance functions
  custom_loss.py            # contrastive/potential/ratio/distance loss functions
  custom_mnist_dataset.py   # Dataset classes; generates analogy quadruples from a labelled image pool
  custom_function.py        # argparse setup (init_parser), logging, PCA/centroid helpers
  custom_ploter.py          # matplotlib helpers (loss/acc curves, embeddings, distance histograms)
  constant_var.py           # the 8 positive / 8 negative analogy permutations
1_preprocessing.ipynb       # how to build the CSV datasets
2_toy_training.ipynb        # minimal training walkthrough
3_text_training.ipynb       # adapting the pipeline to non-image (text) objects
```

## Running

There is **no test suite** and no CI. Validate changes by running the scripts.

```bash
# create venv + REQUIRED output dirs (answer/ embedding/ log/ model/ output/ result/)
./create_venv.sh            # ./create_venv_jetson.sh on Jetson Nano

# train (writes model/<name>.pt, log/<name>.log, result/<name>-*.png)
python3 train_model.py --custom-name myrun --train-file dataset/mnist-train-3000.csv \
    --test-file dataset/mnist-test.csv --dev-file dataset/mnist-dev.csv

# load a saved model and only evaluate
python3 train_model.py --load-model myrun --test-file dataset/mnist-test.csv

# export embeddings, then score / visualise them
python3 train_model.py --custom-name myrun --export-embedding ...
python3 evaluate_classification.py --input mnist     # precision/recall/f1
python3 evaluate_embedding.py --input mnist-test     # PCA + t-SNE figures
```

`python3 train_model.py --help` lists every flag. All flags are defined in
`init_parser` in `analogymodel/custom_function.py`.

**Important:** the scripts assume the directories `log/ model/ result/ output/
answer/ embedding/` already exist and write into them with bare `open(...)` /
`torch.save(...)`; `init_log` opens `log/<name>.log` at startup. Missing dirs =
immediate crash. `create_venv.sh` creates them.

## Models (selected by flags, built in `train_model.py`)

| Flag                        | Class                            | Notes |
|-----------------------------|----------------------------------|-------|
| *(default)*                 | `AnalogyModel`                   | per-object embedding MLPs → concat → decision MLP → sigmoid |
| `--using-analogy-fn`        | `AnalogyModel`                   | replaces concat with an analogy distance `|(A-B)-(C-D)|` |
| `--using-shared-weight`     | `AnalogyModel` (shared `il`)     | the 4 embedding MLPs share weights |
| `--using-old-model`         | `OldAnalogyModel`                | hierarchical: pair → pair → decision |
| `--using-old-model --using-exchange-mean` | `OldAnalogyModelWithExchangeMean` | processes two pairings of the quadruple |
| `--using-contrastive-loss`  | `AnalogyCustomModel`             | Siamese embeddings; loss selected by `--version 1..10` |

`forward(x1,x2,x3,x4)` always returns `(decision_output, emb_a, emb_b, emb_c, emb_d)`.
For contrastive models `decision_output` is `None` (the prediction is recomputed from
embedding distances in `test()`).

## Dataset generation (`LoadByPathAllAnalogyDataset`)

Given a pool CSV (`path,label`) with `number_of_img` images per class, the dataset
synthesises analogy quadruples on the fly. The 8 `positive_permute` /
`negative_permute` forms (`constant_var.py`) encode the equivalent forms of an
analogy and its negatives. `reload()` re-samples the pool each epoch (called from the
training loop), so every epoch sees fresh quadruples. `--fix-dataset` instead loads
pre-generated quadruple CSVs (`LoadByPathAnalogyDataset`).

## Conventions / gotchas

- **Module-level globals in `train_model.py`:** `criteria`, `sub_criteria`,
  `sub_criteria_2` are set in `__main__` and read inside `train()`/`test()` as
  globals, not passed as arguments. Keep that contract if you refactor.
- Many `--*-nn` / `--*-layer` / `--type` flags are marked `[Deprecated]`; the live
  knobs are `--input-layers` / `--decision-layers` (comma-separated widths, e.g.
  `--input-layers 128,128`). `--input-layers ''` = no embedding layers.
- `support_old_format()` maps the old `--type 1..5` onto the new boolean flags.
- Pinned, dated dependencies (`requirements.txt`, torch 1.0.1, scipy 1.2.1). The code
  targets that era; some stdlib/3rd-party APIs have since changed (see review notes if
  modernising).
- File naming is convention-driven: outputs are keyed off `--custom-name`, and
  `evaluate_*` `--input X` expands to `X-{train,test}-{embedding,label}.txt`.
