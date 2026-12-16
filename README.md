# Can You Judge a Steam Game by Its Cover?

Deep Learning for Computer Vision

This project estimates the percentage of positive Steam reviews for released games. A frozen ImageNet ResNet18 encodes each header. A separate branch encodes developer, genre and price. The experiment compares cover-only, metadata-only and combined regressors on identical held-out games.

## Run the end-to-end demo

Use Python 3.12. In the project root, install the dependencies and run either held-out example. On first use, torchvision downloads the official 45 MB ImageNet encoder. All trained regression heads are included.

```sh
python -m pip install -r requirements.txt
python scripts/predict.py --example guardians --compare
python scripts/predict.py --example the_test --compare
```

The command opens the JPEG, pads it to 224 × 224, extracts 512 features, transforms metadata using the training vocabulary, and loads the saved M1, M2 and M5 heads. With `--compare`, it reads the observed review percentage from a separate file only after printing the predictions.

| Example | Metadata only | Cover only | Metadata + cover | Observed |
| --- | ---: | ---: | ---: | ---: |
| Marvel's Guardians of the Galaxy | 65.0% | 82.0% | 83.5% | 94.1% |
| The Test | 94.5% | 82.1% | 80.8% | 96.9% |

For a new game, supply a JPEG or PNG and a UTF-8 JSON file like `examples/guardians/metadata.json`. The fields are `developers` (list of names), `genres` (list of tags), `price` (nonnegative number or null) and optionally `name`. New and infrequent developer names share an unknown entry.

```sh
python scripts/predict.py --header my_header.jpg --metadata my_game.json
```

## macOS certificate error on first run
If the first demo run fails with SSL: CERTIFICATE_VERIFY_FAILED while downloading the ResNet-18 weights, and you installed Python 3.12 from python.org, run the following command in Terminal. Once it finishes, run the demo again.
``` sh
/Applications/Python 3.12/Install Certificates.command
```

## Read or reproduce the experiment

Open `Steam_Cover_Experiment.ipynb` in Jupyter from the project root. The executed notebook includes metrics, plots and four visual error cases. The supplied cache supports offline analysis and refitting after dependency installation. The image encoder is only needed when computing new embeddings from pixels. Original store asset URLs and checksums are in the data files. Cover artwork belongs to the respective rights holders.

Full raw catalog and original image downloads are reproducible using the instructions below.

## Findings
The primary comparison uses 7,158 games with at least 1,000 reviews, including 1,074 test games. Test MAE was 9.454 points for the training mean, 8.717 for the cover alone, 8.298 for metadata and 8.323 for the combined model. The paired gain for adding artwork was −0.024 points (95% bootstrap interval −0.243 to +0.213). Shuffling the combined model’s test covers raised MAE to 9.078. The expanded and developer-disjoint cohorts also have paired intervals that include zero.


## Reproduce from the cache
The reference environment used CPython 3.12, PyTorch 2.5.1+cpu and torchvision 0.20.1+cpu on Linux. Install the CPU build appropriate for your platform, then the remaining dependencies. From the extracted project directory:

```sh
python -m pip install -r requirements.txt
python scripts/verify.py --data data --results results
python scripts/train.py --data data --out reproduced
python scripts/verify.py --data data --results reproduced
```

The verification script checks the 21 saved model results across five runs against individual test predictions, reloads learned checkpoints, rebuilds every paired interval, and checks group and developer isolation. Independent model seeds share the same primary split. Numeric precision can vary between hardware and library versions.

## Rebuild from the original sources
Use a fresh data directory so downloaded images and new hashes can be compared with the reference audit. The metadata file is pinned by revision and SHA-256. The image URLs are live and can change or expire.

```sh
python scripts/prepare.py --data fresh_data
python scripts/features.py --data fresh_data
python scripts/splits.py --data fresh_data
python scripts/train.py --data fresh_data --out fresh_results
python scripts/figures.py --data fresh_data --results fresh_results --out fresh_figures
python scripts/diagnostics.py --data fresh_data --results fresh_results --figures fresh_figures
```

## Results map
| Directory or file | Contents |
| --- | --- |
| data/games.jsonl | Review counts, targets, allowed metadata, header URLs and both split assignments |
| data/embeddings.npz | App IDs, 512-dimensional frozen features and perceptual hashes for valid images |
| data/image_audit.csv | Validity, SHA-256 and dimensions for each attempted header |
| data/excluded_software.jsonl | Rows filtered for software/film tags without a gameplay genre |
| results/split_1000_s4908 | Primary B0, M1–M5 and supplemental developer-only D1 |
| results/split_300_s4908 | Models refitted at the lower review threshold |
| results/developer_split_1000_s4908 | Models refitted with disjoint developer groups |
| results/split_1000_s17 and results/split_1000_s73 | Additional primary M1/M5 training seeds |
| metrics.csv and predictions.jsonl in each run | Test MAE/RMSE and per-game estimates |
| comparison.json and shuffle.csv in each run | Paired 2,000-draw interval and 50 shuffled-cover results per included visual diagnostic |
| preprocessing.json and model .pt files in each run | Training-only feature transforms and learned checkpoint state |

All reported MAE and RMSE values use percentage points. Gain is the metadata-only MAE minus combined-model MAE. The thresholds overlap and genre rows can include the same game.

Dataset: https://huggingface.co/datasets/FronkonGames/steam-games-dataset
Backbone: https://docs.pytorch.org/vision/main/models/generated/torchvision.models.resnet18.html
