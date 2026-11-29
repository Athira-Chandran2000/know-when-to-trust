# Know when to trust your tools

I wanted to see if an agent can tell when a segmentation tool has given it a bad answer, so it can say "I'm not sure" instead of passing it on. I tried this with VoxTell on prostate MRI (Prostate158 dataset).

Demo (results only, no patient images): https://huggingface.co/spaces/Athira4224/know-when-to-trust-demo

## The idea

VoxTell takes a text prompt like "peripheral zone" and returns a mask. I ask for the same structure in four different wordings. If the four masks agree, I trust the answer. If they disagree, the agent abstains. I call the agreement score "prompt stability". It needs no training and no ground truth.

I also tried a small random forest that combines more checks (mask size, number of pieces, overlap with the gland, ADC contrast for lesions), tested with cross-validation.

## What I found (139 cases)

Average Dice when the agent answers everything: whole gland 0.890, central gland 0.862, peripheral zone 0.731, lesion 0.147.

- Prompt stability works as a failure signal for the gland zones. Skipping the 20% least stable cases raises the average Dice by 0.010 to 0.027, depending on the structure. The bootstrap 95% intervals stay above zero.
- The random forest did not clearly beat stability alone. The intervals for the difference include zero.
- One extra paraphrase is enough. More than that adds little.
- With blurred images, the agent abstains more often on the gland zones (peripheral zone: 17% to 47%).
- When I asked for the wrong organ (liver, left kidney), the agent abstained in all 60 requests.

![risk-coverage curve](docs/risk_coverage.png)

## What did not work

- Lesions. VoxTell gave a mask for all 57 cases that have no lesion, and my checks only weakly tell present from absent lesions. With blurred images the lesion confidence even went up while the Dice went down.
- My noise test was too weak to show any effect.
- The wrong-organ check also rejects some valid requests with a single threshold: 3% for the central gland and 30% for the peripheral zone.

## Limits

- One dataset, 139 cases. The stress tests use only 30 cases and the blur and noise levels were picked by me.
- VoxTell may have seen Prostate158 during training, so the Dice values could be too optimistic.
- For the gland zones I defined "failure" as the worst quarter of cases, after looking at the data. Only the lesion threshold (Dice below 0.1) was set beforehand.
- The bootstrap does not include the randomness of training the random forest.
- This is a small study, not a clinical tool, and the agent does not act on its own. I see it as a first step toward calibrated tool use.

## Run it

Code is in `src/kwtt`, scripts are in `scripts/` and should be run in order (01 to 09). I ran the heavy steps (01 and 07) on a Kaggle GPU and the rest on CPU. Settings are in `configs/default.yaml`.

```
pip install -e .
pip install voxtell nnunetv2
python scripts/01_cache_voxtell.py
...
python scripts/09_export_demo.py
```

The Prostate158 data is not included. You need to request it from its authors and accept their research-use terms. For the same reason the demo shows only shuffled, anonymous scores, with no images and no case IDs.

## Credits

VoxTell (DKFZ Medical Image Computing) and Prostate158 (Adams et al.).
