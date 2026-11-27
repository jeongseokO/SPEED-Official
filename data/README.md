# Training and evaluation data

The base instruction-tuning study uses a seeded 20% sample of [allenai/tulu-3-sft-mixture](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture/tree/b14afda60f1bbebe55d5d2fa1e4df5042f97f8be). The separate DocQA study draws on [HotpotQA](https://hotpotqa.github.io/). It retains 47,462 teacher-answered training examples from 60,000 candidates. Evaluation uses the benchmark splits listed in Appendix B of the paper.

To prepare the DocQA files, run these commands **from the repository root**. The archive already contains its own `data/` directory.

~~~bash
curl -fL --retry 3 -o data/data.zip https://zenodo.org/api/records/20057920/files/data.zip/content
echo '3229a74dc3ce522de508c0e51be1b9a2  data/data.zip' | md5sum -c -
unzip -o data/data.zip 'data/*.jsonl' 'data/*.jsonl.meta.json'
wc -l data/teacher_cache_overall.correct_only.all.q60000.r1.jsonl
~~~

The expected line count is 47,462. The matching `.meta.json` describes the selection. The archive also contains 11 MathBench few-shot rows and 8 explanation overrides. Datasets for benchmark evaluation are loaded by their corresponding task definitions. See the [asset manifest](public_dataset_manifest.json), [Zenodo record](https://zenodo.org/records/20057920) and [reproduction guide](../docs/reproduction.md).
