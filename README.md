# Isolated word recognition with hidden Markov models

[Open the notebook](HMM_Speech_Recognition_Presentation.ipynb) · [Test predictions](synthetic_hmm_outputs/test_predictions.csv) · [Run settings and scores](synthetic_hmm_outputs/metrics.json)

This notebook shows how a hidden Markov model (HMM) recognizes a sound pattern over time. It synthesizes three vowel sequences, trains a separate HMM for each one and traces the hidden states behind an example prediction.

The models correctly classified **36 of 36 held-out synthetic examples**. Accuracy and macro-F1 were both **100%**. Training and test clips came from the same generator. Recognition of human speech remains untested in this run.

## What the model learned

Each class has a fixed vowel order. The generator varies pitch, vowel duration, formant frequencies, phase and noise to produce different examples.

| Class | Vowel sequence | Training clips | Test clips | Correct |
| --- | --- | ---: | ---: | ---: |
| Word-A | a → i → u | 24 | 12 | 12 |
| Word-B | u → e → a | 24 | 12 | 12 |
| Word-C | i → o → e | 24 | 12 | 12 |
| **Total** | | **72** | **36** | **36** |

![Most likely hidden-state sequence for a held-out Word-B example](synthetic_hmm_outputs/viterbi_path.png)

The steps show when the model stays in a state and when it advances. The model learns those boundaries without labeled vowel timings.

[Confusion matrix](synthetic_hmm_outputs/confusion_matrix.png) · [Confusion counts](synthetic_hmm_outputs/confusion_matrix.csv) · [Class scores](synthetic_hmm_outputs/classification_report.csv)

## From waveform to prediction

1. Verify that Forward and Backward give the same sequence probability in a small numerical example. Use Viterbi to recover the most likely path.
2. Generate [8 kHz waveforms](synthetic_hmm_outputs/waveform.png) and extract 13 Mel-frequency cepstral coefficients (MFCCs) per frame.
3. Fit a [24-symbol K-Means codebook](synthetic_hmm_outputs/vector_quantization.png) on training frames and map each clip to a sequence of symbols.
4. Fit one three-state left-to-right HMM per class using Baum–Welch for up to 40 iterations. Compare Forward log-likelihoods across the three models to predict each test label.

[Training curves](synthetic_hmm_outputs/training_curves.png) · [Training history](synthetic_hmm_outputs/training_history.csv)

## Noise demonstration

The notebook adds Gaussian noise to one held-out Word-A example at four standard deviations. The predicted class stayed Word-A at 0.00, 0.05, 0.15 and 0.35. The [log-likelihoods](synthetic_hmm_outputs/noise_results.csv) show how the scores changed. This single example cannot establish noise robustness across the test set.

## Run locally

Use Python 3.11 in a fresh environment. From the repository root, run the following commands.

```bash
python -m pip install -r requirements.txt
python -m jupyterlab HMM_Speech_Recognition_Presentation.ipynb
```

Select **Run All**. The default experiment generates all audio locally. It requires no external recordings. The saved run used Python 3.11.9 and seed 42.

With `SAVE_ARTIFACTS = True`, another run overwrites matching files in [synthetic_hmm_outputs/](synthetic_hmm_outputs/) and creates `synthetic_hmm_outputs.zip`. Set the flag to `False` to keep the published results intact during a trial run.

The [saved model bundle](synthetic_hmm_outputs/synthetic_word_hmm.pkl) contains the fitted HMMs and codebook. You can run the notebook without opening the pickle. Only load trusted pickle files after running the imports and defining `DiscreteLeftRightHMM`.

### Optional experiment with real recordings

Create at least two class folders such as `speech_data/yes/` and `speech_data/no/`, with at least five WAV recordings in each. Run the notebook again. It splits the recordings before fitting a new codebook and saves the additional evaluation in `synthetic_hmm_outputs/real_wav/`. The split is by utterance, so speakers may overlap. The published results above cover the synthetic experiment only.

## Course and credits

[Hamedlk80](https://github.com/Hamedlk80) · **Speech and Speaker Recognition** · Professor Zaghari’s course notes, pp. 310–372.
