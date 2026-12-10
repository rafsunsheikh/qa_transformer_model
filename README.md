# Q&A transformer from scratch

A question answering transformer written from scratch in PyTorch, in one Jupyter notebook. It is a learning project: the point is to see how attention, positional encoding and an encoder stack fit together, not to build a model that answers well.

Project page: https://rafsunsheikh.github.io/qa_transformer_model/

Kaggle notebook (August 2023): https://www.kaggle.com/code/rafsunsheikh/q-a-transformer-model-from-scratch

## What it does

The notebook joins each question and its context passage into one input, turns it into word pieces with the BERT tokenizer, and trains a 6 layer, 8 head transformer encoder (about 50.2 million parameters, no pretrained weights) to predict the answer one word piece per input position.

## Results from a real run

The notebook was rerun top to bottom on 10 December 2026 on an Apple M1 Max (PyTorch 2.15, MPS device). The whole notebook, including 20 training epochs, took under five minutes. The outputs saved in the notebook are from that run.

| | Value |
|---|---|
| Training, validation and test examples | 137, 35 and 43 |
| Training loss after epoch 1 | 9.16 |
| Training loss after epoch 20 | 3.09 |
| Loss on the test questions | 7.01 |
| Test answer word pieces predicted correctly | 7.9% |

The training loss keeps falling, but the test loss stays high. The model learns common words, not answers. For example, asked "What is a modem?", it answered "a ism is a the of". With about 200 examples and no pretraining, that is the expected result.

## How to run it

You need Python 3.11 and the dataset file (see "The dataset" below).

```bash
pip install torch transformers scikit-learn nbconvert ipykernel pytest
QA_DATA_PATH=qa_dataset.json QA_EPOCHS=20 \
  jupyter nbconvert --to notebook --execute \
  q-a-transformer-model-from-scratch.ipynb
python -m pytest tests
```

- `QA_DATA_PATH` points at the data file. On Kaggle it defaults to `/kaggle/input/qa-dataset/qa_dataset.json`.
- `QA_EPOCHS` sets the number of training epochs (default 20).
- `QA_MODEL_DIR` sets where the trained model is saved (default: the current folder, or `/kaggle/working` on Kaggle).
- The notebook uses a CUDA GPU or Apple MPS when there is one, and the CPU otherwise.
- The first run downloads the `bert-base-uncased` tokenizer from Hugging Face.

The tests in `tests/` load the model classes straight from the notebook and check that each encoder layer uses the attention mask it is given and that the model predicts one token per input position.

## What changed in 2026

The 2023 notebook did not run top to bottom. These fixes were made:

- The encoder layer used a global `attention_mask` instead of the mask passed to it. It now uses its own argument.
- Answers are padded to the input length, so each answer word piece lines up with the right input position in the loss.
- The model is created before training. The old version tried to load weights that did not exist yet.
- Training runs in batches of 8 for a set number of epochs, and the loss ignores padding.
- Test loss and word piece accuracy are printed, and the predicted answers are shown next to the test questions.
- Cells that printed the whole dataset were cleared.

The 2023 run saved a loss of 0.28. That number came from a run that started from earlier weights and compared misaligned words, so it cannot be compared with the numbers above.

## The dataset

The notebook uses a small private Kaggle dataset of 215 telecommunications questions, each with a context passage and a reference answer. It is not included in this repository. Some of the context passages are taken from Wikipedia articles such as "Telecommunications" (CC BY-SA 4.0). The sources of the rest are not recorded yet, so the dataset is not published here.

To use your own data, point `QA_DATA_PATH` at a JSON list of objects with `question`, `context` and `answer` keys.

## Limits

- The dataset is far too small to train a transformer from nothing, so the answers are poor.
- Accuracy is measured per word piece, not per whole answer.
- The decoder layer class is defined but not used; the model is encoder only.

## Credits

- The attention, feed-forward, positional encoding, encoder and decoder classes, the hyperparameters and parts of the explanations follow Arjun Sarkar's tutorial ["Build your own Transformer from scratch using Pytorch"](https://medium.com/data-science/build-your-own-transformer-from-scratch-using-pytorch-84c850470dcb) (Towards Data Science, April 2023), also published on [DataCamp](https://www.datacamp.com/tutorial/building-a-transformer-with-py-torch).
- The architecture is from Vaswani and others, ["Attention Is All You Need"](https://arxiv.org/abs/1706.03762) (2017). The figures in the notebook are linked from the tutorial above.
- Tokenizer: [bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased) by Google, Apache 2.0 licence.
- The question answering setup and the 2026 fixes are by Rafsun Sheikh.

## Licence

My code is under the MIT licence (see [LICENSE](LICENSE)). The model classes follow Arjun Sarkar's tutorial, credited above, which states no licence of its own. The dataset is not in this repository and is not covered by this licence.
