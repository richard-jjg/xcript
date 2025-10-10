import tkinter as tk
from tkinter import scrolledtext, messagebox, filedialog
import threading
import queue
import time
import json
import os
from dotenv import load_dotenv

# --- Placeholder for real imports ---
import pyaudio
from vosk import Model, KaldiRecognizer
from faster_whisper import WhisperModel
import torch, openai
import numpy as np

# --- Load Environment Variables ---
load_dotenv()

# --- Configuration ---
# Audio settings
SAMPLE_RATE = int(os.getenv("SAMPLE_RATE", 16000))
CHUNK_SECONDS = float(os.getenv("CHUNK_SECONDS", 0.5))
CHUNK_SIZE = int(SAMPLE_RATE * CHUNK_SECONDS)
CHANNELS = int(os.getenv("CHANNELS", 1))

# Vosk model configuration
VOSK_MODEL_PATH = os.getenv("VOSK_MODEL_PATH", "vosk-model-small-en-us-0.15")

# Whisper model configuration
WHISPER_MODEL_NAME = os.getenv("WHISPER_MODEL_NAME", "medium")
WHISPER_VAD = os.getenv("WHISPER_VAD", "true").lower() == "true"
WHISPER_PROCESSING_INTERVAL = float(os.getenv("WHISPER_PROCESSING_INTERVAL", 0.5)) # Process buffer every N seconds

# LLM Configuration
LLM_API_BASE = os.getenv("LLM_API_BASE") # e.g., "http://localhost:1234/v1" for a local server
LLM_API_KEY = os.getenv("LLM_API_KEY")   # Often "not-needed" for local servers
LLM_MODEL = os.getenv("LLM_MODEL")       # The model identifier used by the LLM server

class ASRComparisonApp:
    """
    A Tkinter GUI application for real-time comparison of Vosk and Whisper ASR models,
    with an additional feature to correct Vosk's output using an LLM.
    """
    def __init__(self, root):
        """
        Initializes the application, sets up queues for inter-thread communication,
        and builds the user interface.

        Args:
            root (tk.Tk): The root Tkinter window.
        """
        self.root = root
        self.root.title("ASR Performance Comparison: Vosk vs. Whisper")
        self.root.geometry("1200x800")

        # Queues for passing data between threads
        self.audio_queue_vosk = queue.Queue()
        self.audio_queue_whisper = queue.Queue()
        self.vosk_result_queue = queue.Queue()
        self.llm_input_queue = queue.Queue() # This queue will feed the LLM corrector
        self.llm_result_queue = queue.Queue()
        self.whisper_result_queue = queue.Queue()

        # Threading control
        self.is_recording = threading.Event()
        self.threads = []
        self.vosk_last_partial_len = 0
        self.whisper_last_partial_len = 0

        # Initialize UI
        self.setup_ui()

    def setup_ui(self):
        """Sets up the main user interface layout using Tkinter widgets."""

        # Control Buttons first, packed to the bottom
        button_frame = tk.Frame(self.root)
        button_frame.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=(5, 10))

        self.record_button = tk.Button(button_frame, text="Start Recording", command=self.toggle_recording)
        self.record_button.pack(side=tk.LEFT, padx=5)

        self.new_session_button = tk.Button(button_frame, text="New Session", command=self.new_session)
        self.new_session_button.pack(side=tk.LEFT, padx=5)

        self.export_button = tk.Button(button_frame, text="Export Transcripts", command=self.export_transcripts)
        self.export_button.pack(side=tk.LEFT, padx=5)

        self.exit_button = tk.Button(button_frame, text="Exit", command=self.on_closing)
        self.exit_button.pack(side=tk.RIGHT, padx=5)

        # Main frame
        main_frame = tk.Frame(self.root)
        main_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=(10, 0))

        # Left and Right Panes
        left_pane = tk.Frame(main_frame)
        left_pane.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))
        right_pane = tk.Frame(main_frame)
        right_pane.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(5, 0))

        # Left Pane (Vosk and LLM)
        left_top_frame = tk.LabelFrame(left_pane, text="Vosk Output (Real-time)")
        left_top_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True, pady=(0, 5))
        self.vosk_text = scrolledtext.ScrolledText(left_top_frame, wrap=tk.WORD, state='disabled')
        self.vosk_text.pack(fill=tk.BOTH, expand=True)

        left_bottom_frame = tk.LabelFrame(left_pane, text="LLM Corrected Output")
        left_bottom_frame.pack(side=tk.BOTTOM, fill=tk.BOTH, expand=True, pady=(5, 0))
        self.llm_text = scrolledtext.ScrolledText(left_bottom_frame, wrap=tk.WORD, state='disabled')
        self.llm_text.pack(fill=tk.BOTH, expand=True)

        # Right Pane (Whisper)
        right_frame = tk.LabelFrame(right_pane, text="Whisper Output")
        right_frame.pack(fill=tk.BOTH, expand=True)
        self.whisper_text = scrolledtext.ScrolledText(right_frame, wrap=tk.WORD, state='disabled')
        self.whisper_text.pack(fill=tk.BOTH, expand=True)

        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        # Start the queue processing loop
        self.root.after(100, self.process_queues)

    def update_text_area(self, text_area, text):
        """
        Appends text to a specified scrolled text widget.

        Args:
            text_area (scrolledtext.ScrolledText): The widget to update.
            text (str): The text to append.
        """
        text_area.config(state='normal')
        text_area.insert(tk.END, text)
        text_area.see(tk.END)
        text_area.config(state='disabled')

    def update_vosk_text_area(self, res_type, text):
        """Updates the Vosk text area, handling partial results by replacing them."""
        if res_type == 'final':
            # Treat last partial text as the final one, i.e. keep it - no deleting in display area
            self.vosk_last_partial_len = 0
            return

        self.vosk_text.config(state='normal')        
        # append new text
        if self.vosk_last_partial_len > 0: # If there's a previous partial result
            # Delete the old partial result before inserting the new one
            self.vosk_text.delete(f"end-{self.vosk_last_partial_len + 1}c", tk.END)
        self.vosk_text.insert(tk.END, text)
        self.vosk_last_partial_len = len(text) # Store the length of the new partial result

        self.vosk_text.see(tk.END)
        self.vosk_text.config(state='disabled')

    def update_whisper_text_area(self, res_type, text):
        """Updates the Whisper text area, handling partial results by replacing them."""
        self.whisper_text.config(state='normal')
        if self.whisper_last_partial_len > 0:
            self.whisper_text.delete(f"end-{self.whisper_last_partial_len+1}c", tk.END)

        self.whisper_text.insert(tk.END, text)
        if res_type == 'final':
            self.whisper_last_partial_len = 0
        else: # partial
            self.whisper_last_partial_len = len(text)

        self.whisper_text.see(tk.END)
        self.whisper_text.config(state='disabled')

    def update_llm_text_area(self, text):
        """
        Updates the LLM text area by replacing its entire content.
        This is because the LLM re-processes the whole transcript each time.
        """
        self.llm_text.config(state='normal')
        self.llm_text.delete(1.0, tk.END)
        self.llm_text.insert(tk.END, text)
        self.llm_text.see(tk.END)
        self.llm_text.config(state='disabled')


    def process_queues(self):
        """
        Periodically checks the result queues for new data from the worker threads
        and calls the appropriate UI update functions. This runs on the main UI thread.
        """
        try:
            while not self.vosk_result_queue.empty():
                res_type, res_text = self.vosk_result_queue.get_nowait()
                self.update_vosk_text_area(res_type, res_text)

            while not self.llm_result_queue.empty():
                res = self.llm_result_queue.get_nowait()
                self.update_llm_text_area(res)

            while not self.whisper_result_queue.empty():
                res_type, res_text = self.whisper_result_queue.get_nowait()
                self.update_whisper_text_area(res_type, res_text)

        except queue.Empty:
            pass
        finally:
            # Schedule the next check
            self.root.after(100, self.process_queues)

    def toggle_recording(self):
        """
        Starts or stops the audio recording and transcription threads.
        """
        if self.is_recording.is_set():
            self.is_recording.clear()
            self.record_button.config(text="Start Recording")
            print("Stopped recording.")
        else:
            self.is_recording.set()
            self.record_button.config(text="Stop Recording")
            print("Starting recording...")
            self.start_threads()

    def start_threads(self):
        """
        Initializes and starts all the background worker threads.
        """
        self.threads = [
            threading.Thread(target=self.capture_audio, daemon=True),
            threading.Thread(target=self.transcribe_vosk, daemon=True),
            threading.Thread(target=self.transcribe_whisper, daemon=True),
            threading.Thread(target=self.correct_with_llm, daemon=True),
        ]
        for t in self.threads:
            t.start()

    def new_session(self):
        """
        Clears all text areas and queues to start a fresh session.
        """
        if self.is_recording.is_set():
            messagebox.showwarning("Recording Active", "Please stop recording before starting a new session.")
            return

        for text_widget in [self.vosk_text, self.llm_text, self.whisper_text]:
            text_widget.config(state='normal')
            text_widget.delete(1.0, tk.END)
            text_widget.config(state='disabled')

        # Reset partial text lengths
        self.vosk_last_partial_len = 0
        self.whisper_last_partial_len = 0

        # Clear queues
        queues_to_clear = [self.audio_queue_vosk, self.audio_queue_whisper, self.vosk_result_queue, self.llm_input_queue, self.llm_result_queue, self.whisper_result_queue]
        for q in queues_to_clear:
            while not q.empty():
                q.get()

    def export_transcripts(self):
        """
        Opens a file dialog to save the contents of all three text areas to a text file.
        """
        file_path = filedialog.asksaveasfilename(
            defaultextension=".txt",
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")],
            title="Save Transcripts"
        )
        if not file_path:
            return

        try:
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write("--- VOSK TRANSCRIPT ---\n")
                f.write(self.vosk_text.get(1.0, tk.END))
                f.write("\n\n--- LLM CORRECTED TRANSCRIPT ---\n")
                f.write(self.llm_text.get(1.0, tk.END))
                f.write("\n\n--- WHISPER TRANSCRIPT ---\n")
                f.write(self.whisper_text.get(1.0, tk.END))
            messagebox.showinfo("Success", f"Transcripts exported to {file_path}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to export file: {e}")

    def on_closing(self):
        """
        Handles the application window closing event. Signals threads to stop and destroys the window.
        """
        if self.is_recording.is_set():
            print("Closing: Signalling threads to stop...")
            self.is_recording.clear()
            # The threads are daemons, so the app will exit even if they are stuck.
            # No need for an unreliable time.sleep() or a blocking join().
        self.root.destroy()

    # --- Worker thread functions ---

    def capture_audio(self):
        """
        Worker thread that captures audio from the microphone using PyAudio and puts it into separate queues for each ASR model.
        """
        p = pyaudio.PyAudio()
        stream = p.open(format=pyaudio.paInt16, channels=CHANNELS, rate=SAMPLE_RATE,
                        input=True, frames_per_buffer=CHUNK_SIZE)
        print("Audio capture thread started.")
        total_samples = 0
        while self.is_recording.is_set():
            data = stream.read(CHUNK_SIZE)
            # The timestamp is the number of samples at the start of this chunk
            timestamp_samples = total_samples
            item = (data, timestamp_samples)
            self.audio_queue_vosk.put(item)      # Put audio chunk in Vosk's queue
            self.audio_queue_whisper.put(item)   # Put the same chunk in Whisper's queue
            total_samples += len(data) // 2 # 2 bytes per sample for paInt16
        stream.stop_stream()
        stream.close()
        p.terminate()
        print("Audio capture thread stopped.")

    def transcribe_vosk(self):
        """
        Worker thread that processes audio from a queue using the Vosk model.
        """
        try:
            # Initialize Silero VAD
            model = Model(VOSK_MODEL_PATH)
            recognizer = KaldiRecognizer(model, SAMPLE_RATE)
            recognizer.SetWords(False)
            recognizer.SetPartialWords(False)
        except Exception as e:
            self.vosk_result_queue.put(('final', f"VOSK ERROR: Could not load model. {e}\n"))
            return

        print("Vosk thread started.")
        while self.is_recording.is_set() or not self.audio_queue_vosk.empty():
            try:
                # Wait for a chunk of audio data
                data, _ = self.audio_queue_vosk.get(timeout=1) # Timestamp not used here yet

                # Feed audio to Vosk recognizer
                intermediate_result=recognizer.AcceptWaveform(data)
                partial_result = json.loads(recognizer.PartialResult())
                partial_text = partial_result.get('partial', '')
                # If there is a partial result, send it to the UI
                if partial_text:
                    self.vosk_result_queue.put(('partial', partial_text + " "))

                # If Vosk detects an utterance boundary (end of a sentence)
                if intermediate_result: 
                    self.vosk_result_queue.put(('final', " "))
                    # Get the final text for this utterance
                    final_result = json.loads(recognizer.Result())
                    final_text = final_result.get('text', '')
                    # Send to LLM for correction
                    if final_text:
                        self.llm_input_queue.put(final_text + " ")

            except queue.Empty:
                continue
        # After the loop, process any remaining audio
        final_result = json.loads(recognizer.FinalResult())
        final_text = final_result.get('text', '')
        if final_text:
            self.llm_input_queue.put(final_text)
        print("Vosk thread stopped.")

    def transcribe_whisper(self):
        """
        Worker thread that processes audio from a queue using the faster-whisper model.
        It accumulates audio into a buffer and processes it periodically.
        """
        try:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            compute_type = "float16" if torch.cuda.is_available() else "int8"
            model = WhisperModel(WHISPER_MODEL_NAME, device=device, compute_type=compute_type)
        except Exception as e:
            self.whisper_result_queue.put(('final', f"WHISPER ERROR: Could not load model. {e}\n"))
            return

        print("Whisper thread started.")
        audio_buffer = b''              # Buffer to accumulate audio chunks
        audio_buffer_start_ts = -1      # Timestamp of the start of the buffer
        last_process_time = time.time() # Time of the last transcription
        min_silence_duration = 0.05     # Used to detect sentence breaks

        while self.is_recording.is_set() or not self.audio_queue_whisper.empty() or audio_buffer:
            try:
                # Accumulate audio data from the queue
                # also calc the start and end timestampes, in samples
                while not self.audio_queue_whisper.empty():
                    data, ts = self.audio_queue_whisper.get_nowait()                   
                    audio_buffer += data
                    if audio_buffer_start_ts < 0:
                        audio_buffer_start_ts = ts

                # Process the buffer periodically or if recording has stopped
                should_process = time.time() - last_process_time > WHISPER_PROCESSING_INTERVAL # Time-based trigger
                is_final_run = not self.is_recording.is_set() and audio_buffer

                if (should_process or is_final_run) and audio_buffer:
                    # Convert bytes to float32 numpy array for Whisper
                    audio_np = np.frombuffer(audio_buffer, dtype=np.int16).astype(np.float32) / 32768.0

                    # We use word_timestamps to get segment-level start/end times
                    segments, _ = model.transcribe(
                        audio_np,
                        vad_filter=WHISPER_VAD,
                        vad_parameters=dict(min_silence_duration_ms=50),
                    )

                    current_utterance = ""
                    last_segment_end = 0.0
                    last_para_end = 0.0 # Keep track of where to slice the buffer
                    for segment in segments:                        
                        silence_duration = segment.start - last_segment_end
                        # If there's a significant pause, treat it as a new line (finalized segment)
                        if silence_duration >= min_silence_duration or segment.start > 2.0:
                            self.whisper_result_queue.put(('final', "\n" + current_utterance))
                            current_utterance = ""
                            last_para_end = segment.start
                            
                        current_utterance += segment.text
                        last_segment_end = segment.end

                    if current_utterance:
                        # If this is the final run after recording stops
                        if is_final_run:
                            self.whisper_result_queue.put(('final', "\n" + current_utterance))
                            # Clear the buffer completely
                            audio_buffer = b'' 
                            audio_buffer_start_ts = -1
                        else:
                            # Otherwise, it's a partial result
                            self.whisper_result_queue.put(('partial', "\n" + current_utterance))
                            # Keep the portion of the audio buffer that hasn't been finalized
                            audio_buffer = audio_buffer[2 * int(last_para_end * SAMPLE_RATE):] # 2 bytes per sample
                    else:
                        # After processing, reset buffer and timer
                        audio_buffer = b'' # Clear buffer after processing
                        audio_buffer_start_ts = -1

                    last_process_time = time.time()

                time.sleep(0.1) # Avoid busy-waiting
            except queue.Empty:
                time.sleep(0.1) # Wait for more audio
            except Exception as e:
                self.whisper_result_queue.put(('final', f"WHISPER ERROR: {e}\n"))
                break
        print("Whisper thread stopped.")


    def correct_with_llm(self):
        """
        Worker thread that takes finalized text from Vosk, sends it to an LLM for correction,
        and puts the corrected text into a result queue.
        """
        if not all([LLM_API_BASE, LLM_API_KEY, LLM_MODEL]):
            self.llm_result_queue.put("LLM ERROR: API Base, Key, or Model not configured in .env\n")
            print("LLM corrector thread not started: Missing configuration.")
            return

        try:
            client = openai.OpenAI(
                base_url=LLM_API_BASE,
                api_key=LLM_API_KEY,
            )
            print("LLM corrector client initialized.")
        except Exception as e:
            self.llm_result_queue.put(f"LLM ERROR: Could not initialize client. {e}\n")
            return

        print("LLM corrector thread started.")

        # The system prompt instructs the LLM on how to behave.
        system_prompt = (
            "You are an expert AI editor. Your task is to correct grammar, spelling, "
            "and punctuation in the provided text.\n"
            "- The text is a raw, streaming transcript. As new blocks of text arrive, you must "
            "re-evaluate and re-correct the entire transcript to ensure contextual accuracy.\n"
            "- Maintain the original meaning and tone.\n"
            "- Do not add any new information or summaries.\n"
            "- Only output the corrected text. Do not include any preambles like "
            "'Here is the corrected text:'."
        )        

        text_to_correct = "" # This will hold the cumulative transcript for the LLM
        while self.is_recording.is_set() or not self.llm_input_queue.empty():
            try:
                # Accumulate text from the Vosk output queue
                text_to_correct = (text_to_correct + ' ' + self.llm_input_queue.get(timeout=1)).strip()
            except queue.Empty:
                # If recording stops and there's text left in the buffer, process it.
                if not self.is_recording.is_set() and text_to_correct:
                    pass # The logic below will handle the final processing.
                else:
                    continue # Continue waiting for input

            if text_to_correct:
                try:
                    # Send the entire accumulated text to the LLM for re-correction
                    user_query = f"Correct the following transcript:\n\n---\n{text_to_correct}\n---"
                    completion = client.chat.completions.create(
                        model=LLM_MODEL,
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_query}
                        ],
                        temperature=0.05
                    )
                    # The LLM returns the full, corrected text
                    full_corrected_text = completion.choices[0].message.content.strip()
                    # Put the result in the queue for the UI to display
                    self.llm_result_queue.put(full_corrected_text)
                except Exception as e:
                    self.llm_result_queue.put(f"\nLLM API ERROR: {e}\n")

        print("LLM corrector thread stopped.")

def main():
    """
    Main function to create the Tkinter root window and start the application.
    """
    root = tk.Tk()
    app = ASRComparisonApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
