# ED Wait-Time Prediction

**Can a small AI model read why a patient came to hospital and help predict how long they will wait?**

Project page: https://laithabuhannun.github.io/ed-wait-time/

I tested this on 118,385 de-identified emergency department visits. This was a UTS capstone project done in a team of six. This repo covers the part I worked on: the AI urgency score and testing it in the wait time model.

## What I did

1. Used Qwen2.5-3B, a small open language model run on a Colab GPU, to score 10,750 different complaints from 1 (most urgent) to 5 (least urgent).
2. Found the first version gave almost everyone a 3, so I rewrote the prompt with examples and smaller batches.
3. Checked the scores against how long patients really waited.
4. Added the score to a wait time model and compared Ridge, XGBoost and a neural network.

## Results

| | |
|---|---|
| Visits scored 3 | 86% with the first prompt, **34%** after the fix |
| Best model | XGBoost, off by **about 26 minutes** on average |
| R² on unseen data | 0.20 |
| AI score importance | **3rd** of all the features |

**Median wait by AI urgency score**

![Median wait by urgency score](charts/median_wait.png)

The most urgent group was seen fastest, at 15 minutes. But the wait didn't rise steadily from there. The middle group waited longest, and the match between the AI score and real waits was weak (Spearman 0.195).

## What I learned

- The AI score helped, but how the patient arrived mattered far more.
- Turning a complaint into one number loses detail. Using the full text instead (embeddings plus the first version of the score) did better, with R² of 0.28.
- A wait time also depends on things this data doesn't show, like how many staff and beds were free.

## Limits

- An R² of 0.20 is low. This is a research project, not something to use on real patients.
- Some inputs, such as hospital length of stay, are only known after the patient arrives. A live version would have to leave them out, so its results could be lower.
- The data comes from one hospital.

## Data

The data is [MC-MED](https://physionet.org/content/mc-med/) from PhysioNet. It needs approved access and can't be shared, so **no patient data is in this repo** and the notebook outputs are cleared. With access, put the visits file at `data/visits.csv`.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook ed_wait_time_urgency.ipynb
```

The scoring step needs a GPU. A free Colab T4 is enough.

Built with Python, pandas, scikit-learn, XGBoost, PyTorch and Hugging Face Transformers.
