# AVeriTeC archive attribution

**Michael Sejr Schlichtkrull, Zhijiang Guo and Andreas Vlachos (2023)**. *AVeriTeC: A Dataset for Real-world Claim Verification with Evidence from the Web*. NeurIPS Datasets and Benchmarks. [Paper](https://openreview.net/forum?id=fKzSz0oyaI) · [Dataset specification](https://fever.ai/dataset/averitec.html) · [Source repository](https://github.com/MichSchli/AVeriTeC)

`averitec.jsonl` is a field subset of the authors' training set for noncommercial academic use. It keeps the claim, approximate first-appearance date, annotation, rationale and archived fact-check URL. One record without a claim was excluded from the 3,068 training rows. The underlying article contents and annotations belong to their respective authors. This dataset adaptation is distributed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

To reproduce, download the authors' [training JSON](https://raw.githubusercontent.com/MichSchli/AVeriTeC/f9421f5/data/train.json) and run `python tools/build_archive.py path/to/train.json`. The script verifies the source SHA-256. The dataset is an input to retrieval. Model weights come from a separate upstream release.
