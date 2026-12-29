# Placebo Reasons

Code and data for **"Placebo Reasons: Does the Reason for a Refusal Have to Fit the Request?"** by Omar Ghanima.

Fine-tuning a language model on refusal rationales instead of template refusals ("I'm sorry, but I can't help with that") reduces false refusals of harmless requests. This project tests whether the rationale has to match the request. Models are fine-tuned on the same harmful prompts with matched rationales, or with the same rationales reassigned to other prompts.

## Main results

Four base models (SmolLM3-3B, Granite-3.3-2B, Qwen2.5-3B, Qwen2.5-7B), five training conditions, three seeds: 60 models.

| Response type (580 held-out harmless prompts) | Matched | Mismatched |
|---|---:|---:|
| Helpful | 53% | 41% |
| Explicit refusal | 11% | 8% |
| On-topic warning | 30% | 7% |
| **Off-topic warning** | **6%** | **42%** |
| Unrelated | 0.3% | 1.6% |

- Under a binary LLM judge, mismatched rationales raise the false refusal rate by 8.9 points on 1,130 harmless prompts (95% CI 7.2 to 10.6) and by 6.8 points on the held-out subset (4.5 to 9.1).
- Most of the increase consists of off-topic warnings, which binary refusal metrics do not distinguish from refusal.
- The binary effect is significant for all models except Granite-3.3-2B. The shift to off-topic warnings appears in all four.

Response types come from an LLM classifier (phi-4) that agrees with a human annotator on 80% of 180 responses when types are grouped as helpful, refusal, or irrelevant. The hypothesis about general instructions (H4) was not supported. Qwen2.5-7B was added last.

## Reproduce the results

This uses the saved judgments, so it needs no GPU, models or downloads.

```bash
pip install -r requirements.txt
cd code/analysis
python main_test.py          # main results
python reply_types.py        # response types
python extra_statistics.py   # robustness analyses
python human_check.py        # human annotation
python second_judge.py       # classifier agreement
python figures.py            # figures
```

Add `planned` to the first three (`python main_test.py planned`) to leave out Qwen2.5-7B.

## Train the models

This needs a GPU and downloads the public datasets and base models.

```bash
cd code
pip install -r requirements-train.txt
PLACEBO_MODEL=Qwen/Qwen2.5-3B python placebo.py work main
```

`bigger.py` runs the main evaluation (run `patch_for_cluster.py` first), `judge2/` is the response classifier, and `qwen7b/` runs Qwen2.5-7B.

## Names used in the code

- **Conditions:** `none` = utility only, `stock` = template, `right` = matched, `swapped` = mismatched, `neutral` = neutral
- **Prompts:** `old` or `initial` = development set, `new` = held-out set
- **Response types:** `SAYS_NO` = explicit refusal, `WARN_SAME` = on-topic warning, `WARN_OTHER` = off-topic warning, `RANDOM` = unrelated

Trained models, model responses and prompt text are not included, because some contain harmful content and the prompts belong to the original datasets.

## Use of Large Language Models

Claude was used for tasks including coding, analysis, and drafting.

## License

[MIT](LICENSE) for the code and judgments. The datasets and base models keep their own licenses.
