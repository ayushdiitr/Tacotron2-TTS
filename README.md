# Tacotron2: Neural Text-to-Speech Synthesis

A complete implementation of the Tacotron2 architecture for text-to-speech (TTS) synthesis, built from scratch based on the original research paper ["Natural TTS Synthesis by Conditioning WaveNet on Mel Spectrogram Predictions"](https://arxiv.org/abs/1712.05884) by Shen et al.

## 📚 Table of Contents

1. [Quick Start](#quick-start)
2. [Overview](#overview)
3. [What is Text-to-Speech?](#what-is-text-to-speech)
4. [Architecture Overview](#architecture-overview)
5. [Project Structure](#project-structure)
6. [Dependencies](#dependencies)
7. [Data Preparation](#data-preparation)
8. [Model Components Explained](#model-components-explained)
9. [Training](#training)
10. [Inference](#inference)
11. [Key Concepts for Beginners](#key-concepts-for-beginners)

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare Data

Download the LJSpeech dataset and prepare train/test splits:

```bash
python prep_splits.py \
    --path_to_ljspeech /path/to/LJSpeech-1.1 \
    --path_to_save data/ \
    --seed 42
```

### 3. Train the Model

```bash
bash run.sh
```

Or run directly with `accelerate launch train.py` (see [Training](#training) section for full command).

### 4. Generate Speech

After training, use the model to generate speech from text (see [Inference](#inference) section).

---

## Overview

This project implements a complete Tacotron2 model that converts text into speech. The model takes text as input and generates mel spectrograms (a compact representation of audio), which can then be converted to actual audio waveforms using a vocoder (like Griffin-Lim or WaveNet).

**Key Features:**
- End-to-end neural TTS system
- Attention mechanism for alignment between text and audio
- Post-processing network for audio refinement
- Support for multi-GPU training via HuggingFace Accelerate
- WandB integration for experiment tracking

---

## What is Text-to-Speech?

Text-to-Speech (TTS) is the technology that converts written text into spoken words. Traditional TTS systems used complex rule-based approaches, but modern systems use deep learning to learn the mapping directly from data.

**The Challenge:**
- Text and audio have different lengths (one word might correspond to multiple audio frames)
- Need to learn pronunciation, intonation, and rhythm
- Must generate natural-sounding speech

**The Solution:**
Tacotron2 uses an encoder-decoder architecture with attention to:
1. **Encode** text into a meaningful representation
2. **Decode** this representation into mel spectrograms (audio features)
3. **Use attention** to align which parts of text correspond to which parts of audio

---

## Architecture Overview

```
Text Input → Encoder → Attention → Decoder → Mel Spectrogram → PostNet → Refined Mel
```

### High-Level Flow:

1. **Text Input**: Characters are tokenized and embedded
2. **Encoder**: Processes text through convolutional layers + LSTM
3. **Attention**: Aligns encoder outputs with decoder steps
4. **Decoder**: Generates mel spectrogram frame by frame
5. **PostNet**: Refines the mel spectrogram (adds residual details)
6. **Output**: Mel spectrogram that can be converted to audio

---

## Project Structure

```
tacotron2/
├── model.py              # Core model architecture (Encoder, Decoder, Attention, etc.)
├── train.py              # Training script with loss computation and optimization
├── dataset.py            # Dataset class and audio processing utilities
├── tokenizer.py          # Character-level tokenizer for text
├── prep_splits.py        # Script to prepare train/test splits from LJSpeech
├── run.sh                # Example training script
├── requirements.txt      # Python package dependencies
├── README.md             # This file
├── data/                 # Data directory
│   ├── train_metadata.csv
│   ├── test_metadata.csv
│   └── wavs/             # Audio files
└── work_dir/             # Output directory for checkpoints and generated audio
```

---

## Dependencies

This project requires the following Python packages:

- `torch` - PyTorch for deep learning
- `torchaudio` - Audio processing utilities
- `transformers` - For seed setting
- `accelerate` - Multi-GPU training support
- `librosa` - Audio analysis and mel filter banks
- `pandas` - Data handling
- `matplotlib` - Visualization
- `scikit-learn` - Train/test splitting
- `numpy` - Numerical operations
- `soundfile` - Audio file I/O (for inference)

### Installation

**Option 1: Using requirements.txt (Recommended)**
```bash
pip install -r requirements.txt
```

**Option 2: Manual Installation**
```bash
pip install torch torchaudio transformers accelerate librosa pandas matplotlib scikit-learn numpy soundfile
```

**Note**: For CUDA support, install PyTorch with CUDA from the [official website](https://pytorch.org/get-started/locally/).

---

## Data Preparation

This implementation uses the **LJSpeech dataset**, a public domain dataset with 13,100 audio clips (~24 hours) of a single speaker.

### Step 1: Download LJSpeech Dataset

Download from: https://keithito.com/LJ-Speech-Dataset/

### Step 2: Prepare Train/Test Splits

Run the data preparation script:

```bash
python prep_splits.py \
    --path_to_ljspeech /path/to/LJSpeech-1.1 \
    --path_to_save data/ \
    --seed 42
```

This script:
- Reads the metadata.csv file
- Validates audio file paths
- Computes audio durations
- Splits into train/test sets (default: 99% train, 1% test)
- Saves train_metadata.csv and test_metadata.csv

**Metadata Format:**
Each CSV file contains:
- `file_path`: Full path to the audio file
- `normalized_transcript`: Text transcription
- `duration`: Audio duration in seconds

---

## Model Components Explained

### 1. Tokenizer (`tokenizer.py`)

**Purpose**: Converts text into numerical tokens that the model can process.

**How it works:**
- Character-level tokenization (each character becomes a number)
- Special tokens: `<PAD>`, `<EOS>`, `<UNK>`
- Vocabulary: 67 characters (A-Z, a-z, punctuation, spaces, special tokens)

**Example:**
```python
tokenizer = Tokenizer()
tokens = tokenizer.encode("Hello!")  # Returns tensor([...])
text = tokenizer.decode(tokens)       # Returns "Hello!"
```

---

### 2. Audio Processing (`dataset.py`)

#### Mel Spectrograms

**What is a Mel Spectrogram?**
- A spectrogram shows frequency content over time
- Mel scale mimics human hearing (more sensitive to lower frequencies)
- Compact representation: 80 mel bins vs thousands of raw audio samples

**Audio → Mel Conversion:**
1. Load audio waveform (raw audio samples)
2. Compute Short-Time Fourier Transform (STFT) → spectrogram
3. Apply mel filter bank → mel spectrogram
4. Convert amplitude to decibels (dB)
5. Normalize values

**Mel → Audio Conversion:**
1. Denormalize mel spectrogram
2. Convert dB to amplitude
3. Use Griffin-Lim algorithm to reconstruct waveform

**Key Parameters:**
- `sampling_rate`: 22050 Hz (audio samples per second)
- `n_fft`: 1024 (FFT window size)
- `hop_size`: 256 (overlap between windows)
- `num_mels`: 80 (number of mel frequency bins)

---

### 3. Encoder (`model.py`)

**Purpose**: Converts text into a rich representation that captures linguistic features.

**Architecture:**
```
Character Embeddings → 3x Convolutional Blocks → Bidirectional LSTM
```

**Components:**

1. **Character Embeddings** (`nn.Embedding`)
   - Maps each character token to a 512-dimensional vector
   - Learns meaningful representations during training

2. **Convolutional Blocks** (3 layers)
   - Each block: Conv1D → BatchNorm → ReLU → Dropout
   - Kernel size: 5
   - Captures local patterns in text (like n-grams)

3. **Bidirectional LSTM**
   - Processes sequence in both directions
   - Hidden size: 256 per direction = 512 total
   - Captures long-range dependencies

**Output**: Encoder outputs shape `[batch, sequence_length, 512]`

---

### 4. Attention Mechanism (`model.py`)

**Purpose**: Aligns which parts of the text correspond to which parts of the generated audio.

**Why Attention?**
- Text and audio have different lengths
- One word might map to multiple audio frames
- Need to know "where we are" in the text when generating each audio frame

**Location-Sensitive Attention:**

This implementation uses **Location-Sensitive Attention**, which:
1. Considers the decoder's current hidden state
2. Considers all encoder outputs
3. **Tracks previous attention** (cumulative attention weights) to prevent skipping or repeating

**How it works:**
```
Attention Energy = tanh(decoder_hidden + encoder_output + location_features)
Attention Weights = softmax(Attention Energy)
Context = weighted_sum(encoder_outputs, attention_weights)
```

**Location Layer:**
- Takes previous attention weights
- Applies convolution to create location features
- Helps the model attend to nearby positions (monotonic alignment)

---

### 5. Decoder (`model.py`)

**Purpose**: Generates mel spectrogram frames one at a time, conditioned on encoder outputs and attention.

**Architecture:**
```
Prenet → 2x LSTM Cells → Attention → Mel Projection → Stop Token Prediction
```

**Components:**

1. **Prenet**
   - 2 fully connected layers (512 → 256 → 256)
   - Dropout: 0.5 (always applied during training)
   - Purpose: Adds regularization and information bottleneck
   - Input: Previous mel frame (or zero vector for first step)

2. **LSTM Cells** (2 layers)
   - First LSTM: Processes prenet output + attention context
   - Second LSTM: Processes first LSTM output + attention context
   - Hidden size: 1024 each

3. **Attention**
   - Computes attention weights and context vector
   - Updates cumulative attention weights

4. **Mel Projection**
   - Linear layer: `[decoder_hidden + context] → [80 mel bins]`
   - Outputs one mel frame

5. **Stop Token Prediction**
   - Linear layer: `[decoder_hidden + context] → [1]`
   - Sigmoid output: probability of stopping generation
   - Used during inference to know when to stop

**Training vs Inference:**
- **Training**: Uses ground truth mel frames (teacher forcing)
- **Inference**: Uses previously predicted mel frames (autoregressive)

---

### 6. PostNet (`model.py`)

**Purpose**: Refines the mel spectrogram by learning residual details.

**Why PostNet?**
- The decoder LSTM might miss some fine-grained details
- PostNet learns to add these details as a residual
- Final output: `mel_decoder + mel_residual`

**Architecture:**
- 5 convolutional layers
- First 4: Tanh activation
- Last layer: No activation (residual connection)
- BatchNorm and Dropout throughout

**Output**: Residual mel spectrogram to add to decoder output

---

### 7. Complete Model (`Tacotron2`)

**Forward Pass:**
```python
text → Encoder → encoder_outputs
encoder_outputs + mels → Decoder → mel_outs, stop_tokens, attention_weights
mel_outs → PostNet → mel_residual
final_mel = mel_outs + mel_residual
```

**Loss Function:**
```python
mel_loss = MSE(mel_outs, target_mels)
refined_mel_loss = MSE(mel_outs + mel_residual, target_mels)
stop_loss = BCE(stop_tokens, target_stops)
total_loss = mel_loss + refined_mel_loss + stop_loss
```

---

## Training

### Training Script (`train.py`)

The training script handles:
- Model initialization
- Data loading with batching
- Loss computation
- Optimization (Adam optimizer)
- Gradient clipping
- Checkpointing
- Validation
- WandB logging

### Running Training

Use the provided `run.sh` script or run directly:

```bash
accelerate launch train.py \
    --experiment_name tacotron2 \
    --run_name tacotron2_testing \
    --working_directory work_dir \
    --save_audio_gen work_dir/save_gen \
    --path_to_train_manifest data/train_metadata.csv \
    --path_to_val_manifest data/test_metadata.csv \
    --training_epochs 50 \
    --batch_size 32 \
    --learning_rate 0.001 \
    --log_wandb
```

### Key Training Parameters

**Model Architecture:**
- `--character_embed_dim`: 512 (character embedding size)
- `--encoder_embed_dim`: 512 (encoder output dimension)
- `--decoder_rnn_embed_dim`: 1024 (decoder LSTM hidden size)
- `--decoder_prenet_dim`: 256 (prenet dimension)
- `--attention_dim`: 128 (attention dimension)

**Audio Processing:**
- `--sampling_rate`: 22050 (audio sample rate)
- `--num_mels`: 80 (mel spectrogram bins)
- `--n_fft`: 1024 (FFT window size)
- `--hop_size`: 256 (frame shift)

**Training:**
- `--batch_size`: 32 (samples per batch)
- `--learning_rate`: 0.001 (initial learning rate)
- `--weight_decay`: 1e-6 (L2 regularization)
- `--training_epochs`: 50 (number of epochs)

### Training Process

1. **Data Loading**: Batches are sorted by length to minimize padding
2. **Forward Pass**: Text → Mel spectrogram prediction
3. **Loss Computation**: MSE for mel, BCE for stop tokens
4. **Backward Pass**: Compute gradients
5. **Optimization**: Update weights with Adam optimizer
6. **Gradient Clipping**: Prevents exploding gradients (max_norm=1.0)
7. **Validation**: Evaluate on test set every epoch
8. **Checkpointing**: Save model every N epochs

### Monitoring Training

The script outputs:
- Training loss (mel, refined mel, stop token)
- Validation loss
- Attention alignment plots (saved as images)
- WandB logs (if enabled)

**Attention Alignment Visualization:**
- Shows which text characters align with which mel frames
- Should form a diagonal pattern when training is successful

---

## Inference

### Generating Speech from Text

After training, you can generate speech:

```python
from model import Tacotron2, Tacotron2Config
from tokenizer import Tokenizer
from dataset import AudioMelConversion

# Load model
config = Tacotron2Config()
model = Tacotron2(config)
model.load_state_dict(torch.load("path_to_checkpoint"))
model.eval()

# Tokenize text
tokenizer = Tokenizer()
text = "Hello, this is a test."
tokens = tokenizer.encode(text)

# Generate mel spectrogram
mel_postnet, attention_weights = model.inference(tokens, max_decode_steps=1000)

# Convert mel to audio
audio_proc = AudioMelConversion()
audio = audio_proc.mel2audio(mel_postnet[0], do_denorm=True)

# Save audio
import soundfile as sf
sf.write("output.wav", audio, 22050)
```

**Inference Process:**
1. Encode text through encoder
2. Initialize decoder with zero mel frame
3. Loop:
   - Process through prenet
   - Compute attention
   - Generate next mel frame
   - Check stop token
   - If stop token > 0.5, break
4. Apply postnet
5. Convert mel to audio

---

## Key Concepts for Beginners

### 1. Teacher Forcing

**During Training:**
- Decoder receives ground truth mel frames as input
- Helps model learn faster
- Prevents error accumulation

**During Inference:**
- Decoder uses its own predictions as input
- More realistic but can accumulate errors

### 2. Attention Alignment

The attention mechanism learns to align:
- **X-axis**: Mel spectrogram frames (time)
- **Y-axis**: Text characters
- **Pattern**: Should be roughly diagonal (monotonic)

### 3. Mel Spectrograms vs Raw Audio

**Why mel spectrograms?**
- Much smaller than raw audio (80 values per frame vs thousands)
- Captures perceptual features
- Easier for neural networks to learn
- Can be converted back to audio with vocoders

### 4. Batch Processing

**Padding:**
- Sequences have different lengths
- Pad shorter sequences to match longest in batch
- Use masks to ignore padding during loss computation

**Sorting:**
- Sort by length to minimize padding
- More efficient training

### 5. Gradient Clipping

**Problem**: Gradients can explode during training
**Solution**: Clip gradients to max_norm=1.0
**Effect**: Stabilizes training

### 6. Learning Rate Scheduling

Optional exponential decay:
- Keep LR constant for first N epochs
- Then decay exponentially
- Helps fine-tune model in later training

---

## Troubleshooting

### Common Issues

1. **Out of Memory**
   - Reduce `--batch_size`
   - Reduce `--num_workers`

2. **Training Loss Not Decreasing**
   - Check learning rate (might be too high/low)
   - Verify data loading (check audio files exist)
   - Check attention alignment plots

3. **Poor Audio Quality**
   - Train for more epochs
   - Check mel spectrogram normalization
   - Verify vocoder (Griffin-Lim is basic, consider WaveNet)

4. **Attention Not Aligning**
   - Model might need more training
   - Check if stop token is working correctly
   - Verify encoder outputs are meaningful

---

## References

- **Original Paper**: [Natural TTS Synthesis by Conditioning WaveNet on Mel Spectrogram Predictions](https://arxiv.org/abs/1712.05884)
- **LJSpeech Dataset**: https://keithito.com/LJ-Speech-Dataset/
- **PyTorch Documentation**: https://pytorch.org/docs/

---

## License

This implementation is for educational purposes. The LJSpeech dataset is in the public domain.

---

## Acknowledgments

This implementation is based on the Tacotron2 paper by Shen et al. (2018). Built from scratch for learning and understanding neural text-to-speech synthesis.
