# Speaker baseline context and perceived certainty

How closely do changes in a speech model's ratings follow changes in listener judgments when the target waveform stays fixed? This repository accompanies *Speaker Baseline-Conditioned Certainty Perception: A Counterfactual Comparison of Human Listeners and a Speech LLM*.

## Reproduce Tables 2–4

Run the following command with Python 3.10 or later. The analysis uses only the standard library and requires no GPU or recordings.

```sh
python analyze.py
```

[analyze.py](analyze.py) includes eight rows of aggregate data. Each row stores the sum of three listener ratings for each condition, followed by the model's three scores. Divide the sums by three to recover the unrounded listener means. Each target gets equal weight. All ratings use a 1–7 scale from very uncertain to very certain.

| Condition | Audio before the four targets in a block |
| --- | --- |
| A | No added reference |
| B | Two references from the target speaker |
| C | Two references from a third speaker |

The same eight Mandarin targets were used across conditions. Different listeners rated a given target across conditions. For a model request ending at target j, the input included the scheduled references followed by targets 1 through j in order. Each request asked for the score of the final clip. Even A included previous targets after the first item.

| Mean absolute difference from the listener panel | Qwen2-Audio | Constant baseline |
| --- | ---: | ---: |
| Ratings (24 cells) | 0.972 | 1.056 |
| B minus A shifts (8 targets) | 0.875 | 0.708 |
| B minus C shifts (8 targets) | 0.458 | 0.458 |

These comparisons are exploratory. The fixed rating of 5 was chosen after inspecting the model's modal output. Any constant predicts zero shift. S01-T4 was the only target where the model changed its score. The script also reports a sensitivity check omitting that target. The main results retain all targets. The distances measure agreement with this panel, not a speaker's actual certainty.

## Optional inference on your own recordings

[inference.py](inference.py) contains the fixed Mandarin rating prompt, pilot and formal input assembly, decoding, and score parsing. Use only recordings you have permission to process. Keep inputs and generated logs outside the repository.

For formal mode, supply a ZIP with speaker folders named `錄音者 1`, `錄音者 2`, and `錄音者 3`. Each contains R1.m4a and R2.m4a. The first two also contain T1.m4a through T4.m4a. Use a new output directory for each run. Validate input and build the 24-request plan without loading the model:

```sh
python inference.py --mode formal --input ../recordings.zip --out ../plan --dry-run
```

Full inference requires FFmpeg on PATH, CUDA, NumPy, PyTorch, Transformers, Accelerate and huggingface_hub. The study used Python 3.11.16, PyTorch 2.14.1+cu126, Transformers 4.51.3, Accelerate 1.16.0 and FFmpeg 9.1. The script selects BF16 when supported, otherwise FP16. The reported run used BF16, automatic device placement, sampling disabled and a 16-token generation limit. The script contacts Hugging Face for model metadata and weights. It decodes audio locally.

```sh
python inference.py --mode formal --input ../recordings.zip --out ../formal --revision 0a095220c30b7b31434169c3086508ef3ea5bf0a
```

[Qwen2-Audio-7B-Instruct model card](https://huggingface.co/Qwen/Qwen2-Audio-7B-Instruct) · [Study revision](https://huggingface.co/Qwen/Qwen2-Audio-7B-Instruct/tree/0a095220c30b7b31434169c3086508ef3ea5bf0a). The model license is Apache 2.0 and does not cover study recordings.

## Scope and privacy

The public files exclude recordings, individual listener ratings, raw run logs and model weights. The aggregate data support the point estimates and contrasts in Tables 2–4. Recomputing the listener bootstrap, ordinal agreement and leave-one-listener-out analysis requires participant-level data. The inference script covers pilot and formal runs only. New recordings will produce a different experiment.
