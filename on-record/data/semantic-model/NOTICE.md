# Local inference model

On Record uses the Sentence Transformers English natural language inference model `cross-encoder/nli-MiniLM2-L6-H768`. The publisher released the model under the Apache License 2.0. Its three output classes are contradiction, entailment, and neutral. On Record checks entailment in both directions when comparing certain English claims with historical reviews. [Publisher's model card and license declaration](https://huggingface.co/cross-encoder/nli-MiniLM2-L6-H768/blob/b95119ce93d3e065de6214e38cd4a97b0f2f2c6d/README.md) · [Apache License 2.0](./LICENSE.txt)

The source checkout installs model files with `python tools/install_semantic_model.py`. Use `python tools/install_semantic_model.py --check` to verify a checkout or an offline bundle. The installer uses revision `b95119ce93d3e065de6214e38cd4a97b0f2f2c6d` and verifies each file before installation. The local filename `model.onnx` refers to the publisher's quantized AVX2 export. The license text comes from the Apache Software Foundation. [Pinned upstream repository](https://huggingface.co/cross-encoder/nli-MiniLM2-L6-H768/tree/b95119ce93d3e065de6214e38cd4a97b0f2f2c6d)

| Local file | Original file | SHA-256 |
| --- | --- | --- |
| model.onnx | [onnx/model_quint8_avx2.onnx](https://huggingface.co/cross-encoder/nli-MiniLM2-L6-H768/resolve/b95119ce93d3e065de6214e38cd4a97b0f2f2c6d/onnx/model_quint8_avx2.onnx?download=true) | `44391a5241a62e0083c1a8899a71e69a092b95aea5ba89e14062925468eceac7` |
| tokenizer.json | [tokenizer.json](https://huggingface.co/cross-encoder/nli-MiniLM2-L6-H768/resolve/b95119ce93d3e065de6214e38cd4a97b0f2f2c6d/tokenizer.json) | `82139106e603ee4e1d5bc99d056ccbed5a92bc24848b1b5a7137c26e00d0dbf6` |
| config.json | [config.json](https://huggingface.co/cross-encoder/nli-MiniLM2-L6-H768/resolve/b95119ce93d3e065de6214e38cd4a97b0f2f2c6d/config.json) | `8b0e41caff7567c0f53e6983f35591c3dec59507c9173ab125c5823394fb57f3` |
| LICENSE.txt | [LICENSE-2.0.txt](https://www.apache.org/licenses/LICENSE-2.0.txt) | `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30` |
