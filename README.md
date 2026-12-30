# Handwritten medicine transcription

This project reads one handwritten medicine name per image. The selected checkpoint is [shubham879/trocr-prescription](https://huggingface.co/shubham879/trocr-prescription). On 889 validation images it achieved 28.23% exact match, with 35 incorrect dictionary matches. The main limitation is the quality of the proxy dictionary. These results do not support clinical use.

[Validation and sampling results](RESULTS.md) · [RL plan](RL.md) · [Proposed evaluation](Task3.md)

## Predict on a folder

Install the dependencies in a Python 3.12 virtual environment. The first run downloads the selected open weights. The script runs on GPU if available, otherwise on CPU. Use a UTF-8 text file with one medicine name per line.

```bash
python -m pip install -r requirements.txt
python predict.py --images ./images --lexicon lexicon.txt --out preds.csv
```

The output is sorted by filename with one row per image and columns `filename,prediction`. Supply your own authorized images. No dataset, reference labels or derived dictionary are included.

## Reproduce

Use Python 3.12 and a free Colab T4. Run from the project root in a fresh environment with internet access for the first weight download.

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python run.py /content/Dataset
python predict.py --images /content/Dataset/Test_Set_500 --lexicon private_lexicon.txt --out preds.csv
```

Point run.py to the extracted folder containing Train_Label.csv (Images, Text), Train_Set and Test_Set_500. The archive has 486 test JPGs despite its folder name. The evaluation and prediction code never reads test labels. If the provider supplies a lexicon, place a plain UTF-8 file with one entry per line at Dataset/lexicon.txt and use that path instead of private_lexicon.txt. With no file, run.py builds a private proxy only from the training partition. The CLI can also run directly with a reviewer-supplied list and the saved selection.

Use a seeded NumPy permutation equivalent to the original sklearn split (seed 42, 20% rounded up). Keep 3,556 development rows and 889 validation rows. No writer IDs are available for grouping. We score lowercased, trimmed full strings, keeping hyphens, digits and punctuation. The decoder only restores unambiguous dictionary casing. It never forces the closest string. The public checkpoint IDs and immutable revisions are in predict.py. One model at a time, eight crops per batch, no paid inference. All models use greedy decoding to control for differing saved beam settings. Earlier notebook numbers can differ.

We minimize the count of errors plus four times the count of wrong dictionary hits. This reflects higher concern about substitution, with no validated clinical cost ratio. Always check blanks and CER separately. A system can lower its collision count by emitting nonsense. The dictionary is not a complete register of medicines. No claims of clinical safety or hidden test performance.

The run creates metrics.json, RESULTS.md, selected.json, preds.csv and an allowlisted Submission.zip. Only distribute approved code, aggregate results and required test predictions. Keep inputs and training labels private. Never publish the whole Colab working directory. For the reward design and training plan see RL.md. Task3.md contains the proposed benchmark.

## Reporting and remaining uncertainty

The original training split contains 997 distinct normalized strings. Of 889 validation crops, 156 have reference strings absent from this proxy. Using it as a hard output vocabulary would force errors on those examples. Free-form decoding avoids that ceiling. Checkpoint pretraining may include related public data and exact overlap has not been independently established.

## Provenance

The validation metrics and sampling counts were restored from the original Colab console after the session reset. The test CSV was regenerated separately with predict.py using the same selected weights and greedy decoding on CPU. The original run used Transformers 4.57.3 on a Tesla T4. Hardware and dependency versions can affect individual outputs, particularly sampling.

AI assistance included model research, implementation, debugging, experiment design, automated testing, result recovery, inference and documentation. The OCR checkpoints ran locally without paid model APIs.
