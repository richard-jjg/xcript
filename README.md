# X-Cript: Real-Time ASR Comparison Tool

X-Cript is a desktop application built with Python and Tkinter for real-time, side-by-side comparison of Automatic Speech Recognition (ASR) models. It simultaneously transcribes microphone input using [Vosk](https://alphacephei.com/vosk/) for low-latency feedback and [Whisper](https://github.com/openai/whisper) (via `faster-whisper`) for high accuracy.

Additionally, it features an integration with a local Large Language Model (LLM) to provide a live, corrected version of the Vosk transcript, fixing grammar, punctuation, and spelling mistakes on the fly.

<p align="center">
  <video src="data/demo.mp4" controls="controls" style="max-width: 720px;"></video>
</p>

## Features

- **Dual ASR Transcription**: See real-time transcripts from both Vosk and Whisper simultaneously.
- **Low-Latency Partial Results**: Vosk provides near-instant feedback as you speak; latency around 100+ ms.
- **High-Accuracy Final Transcripts**: Whisper processes audio in chunks to deliver more accurate, finalized text; latency around 500+ ms.
- **Live LLM Correction**: The raw Vosk transcript is continuously sent to a local LLM (like one running in LM Studio or Ollama) for grammar and punctuation correction.
- **Simple UI**: A clean, three-panel interface to easily compare the outputs.
- **Session Management**: Start, stop, and clear sessions with the click of a button.
- **Export Functionality**: Save the transcripts from all three panels (Vosk, LLM, Whisper) to a single text file.
- **Configurable**: Easily change ASR models, audio settings, and LLM endpoints via an environment file.

## How It Works

The application uses a multi-threaded architecture to ensure the user interface remains responsive while performing intensive ASR and LLM tasks in the background.

1.  **Audio Capture Thread**: Captures audio from the microphone and places it into two separate queues, one for each ASR model.
2.  **Vosk Thread**: Consumes audio from its queue and produces very fast partial and final results. Finalized text is passed to the LLM input queue.
3.  **Whisper Thread**: Consumes audio from its queue, buffers it, and processes it periodically to generate more accurate transcriptions.
4.  **LLM Corrector Thread**: Takes the finalized text from Vosk, combines it with previous text, and sends the entire transcript to an LLM for correction. It then displays the full, corrected version.
5.  **Main UI Thread**: Runs the Tkinter event loop, updating the text boxes with results from the various worker threads.

## Requirements

### System Dependencies
- **PortAudio**: Required by the `pyaudio` library.
  - On Debian/Ubuntu: `sudo apt-get install portaudio19-dev`
  - On macOS (using Homebrew): `brew install portaudio`
  - On Windows: You may need to install it via a package manager like Chocolatey or download pre-compiled binaries.

### Python Dependencies

The project's dependencies are listed below. You can install them all at once using the provided command.

```
numpy
openai
pyaudio
python-dotenv
torch
vosk
faster-whisper
```

## Installation

1.  **Clone the repository:**
    ```bash
    git clone <your-repo-url>
    cd xcript
    ```

2.  **Create a virtual environment (recommended):**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```

3.  **Install the required Python packages:**
    ```bash
    pip install numpy openai pyaudio python-dotenv torch vosk faster-whisper
    ```

4.  **Download a Vosk model:**
    Download a model from the [Vosk models page](https://alphacephei.com/vosk/models) (e.g., `vosk-model-small-en-us-0.15`) and extract it into your project directory.

## Configuration

The application is configured using a `.env` file.

1.  Create a file named `.env` in the root of the project directory.

2.  Copy the contents of the example below into your `.env` file and modify the values as needed.

    ```ini
    # .env.example

    # --- Audio Settings ---
    SAMPLE_RATE=16000
    CHUNK_SECONDS=0.5

    # --- Vosk Model ---
    # Path to the Vosk model folder you downloaded
    VOSK_MODEL_PATH="vosk-model-small-en-us-0.15"

    # --- Whisper Model ---
    # Model will be downloaded automatically by faster-whisper on first run.
    # Options: tiny, base, small, medium, large-v2, etc.
    WHISPER_MODEL_NAME="medium"
    WHISPER_VAD="true" # Use Voice Activity Detection
    WHISPER_PROCESSING_INTERVAL=0.5 # How often to process the audio buffer (in seconds)

    # --- LLM Corrector ---
    # Set this to the base URL of your local OpenAI-compatible server
    # (e.g., from LM Studio, Ollama with Open-WebUI, etc.)
    LLM_API_BASE="http://localhost:1234/v1"
    LLM_API_KEY="not-needed" # API key, often not needed for local servers
    LLM_MODEL="local-model" # The model identifier used by your local server
    ```

    **Note on LLM:** For the LLM correction to work, you need to be running a local AI model server that exposes an OpenAI-compatible API endpoint. Popular options include LM Studio or Ollama paired with a compatible web UI.

## Usage

Once you have installed the dependencies and configured your `.env` file, run the application:

```bash
python main.py
```

- **Start/Stop Recording**: Toggles the microphone capture and transcription.
- **New Session**: Clears all text areas and resets the transcription history.
- **Export Transcripts**: Saves the current content of all three text boxes to a `.txt` file.
- **Exit**: Closes the application.

## License

This project is licensed under the MIT License - see the LICENSE file for details.