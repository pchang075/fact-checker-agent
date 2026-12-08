# Optional English sentence embeddings

On Record uses the Sentence Transformers [`all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) English model for cosine similarity. It maps text to 384-dimensional sentence vectors. The app averages the active token vectors, applies L2 normalization, and takes the dot product between the checked statement and a shortlisted archival claim. Scores range from −1 to 1 and describe archive match relevance. Retrieval order and source annotations use cosine. The existing evidence checks determine the verdict.

The publisher releases the model under [Apache License 2.0](../semantic-model/LICENSE.txt). The installer pins publisher revision [`d83dd3760b5bfe921f2fe125446b17bf0b7eda8c`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/d83dd3760b5bfe921f2fe125446b17bf0b7eda8c). The model file is the publisher's quantized AVX2 ONNX export. Inference runs locally and requires the same CPU runtime dependencies as the local NLI stage. The app continues with lexical retrieval when the model files or compatible runtime are unavailable.

| Local file | Publisher file | Size | SHA-256 |
| --- | --- | ---: | --- |
| `model.onnx` | [`onnx/model_quint8_avx2.onnx`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/d83dd3760b5bfe921f2fe125446b17bf0b7eda8c/onnx/model_quint8_avx2.onnx) | 23,046,789 bytes | `b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21` |
| `tokenizer.json` | [`tokenizer.json`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/d83dd3760b5bfe921f2fe125446b17bf0b7eda8c/tokenizer.json) | 466,247 bytes | `be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037` |

Install with `python tools/install_semantic_model.py --with-similarity`. Verify local files without downloading with `python tools/install_semantic_model.py --check --with-similarity`.
