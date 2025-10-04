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
from silero_vad import load_silero_vad, get_speech_timestamps
from transformers import pipeline
from deepmultilingualpunctuation import PunctuationModel
# --- Load Environment Variables ---
load_dotenv()

# --- Configuration ---
SAMPLE_RATE = int(os.getenv("SAMPLE_RATE", 16000))
CHUNK_SECONDS = float(os.getenv("CHUNK_SECONDS", 0.5))
CHUNK_SIZE = int(SAMPLE_RATE * CHUNK_SECONDS)
CHANNELS = int(os.getenv("CHANNELS", 1))
VOSK_MODEL_PATH = os.getenv("VOSK_MODEL_PATH", "vosk-model-small-en-us-0.15")
WHISPER_MODEL_NAME = os.getenv("WHISPER_MODEL_NAME", "medium")
WHISPER_VAD = os.getenv("WHISPER_VAD", "true").lower() == "true"
WHISPER_PROCESSING_INTERVAL = float(os.getenv("WHISPER_PROCESSING_INTERVAL", 0.5)) # Process buffer every N seconds

# LLM Configuration
LLM_API_BASE = os.getenv("LLM_API_BASE")
LLM_API_KEY = os.getenv("LLM_API_KEY")
LLM_MODEL = os.getenv("LLM_MODEL")

class ASRComparisonApp:
    def __init__(self, root):
        self.root = root
        self.root.title("ASR Performance Comparison: Vosk vs. Whisper")
        self.root.geometry("1200x800")

        self.audio_queue_vosk = queue.Queue()
        self.audio_queue_whisper = queue.Queue()
        self.vosk_result_queue = queue.Queue()
        self.llm_input_queue = queue.Queue() # This queue will feed the LLM corrector
        self.llm_result_queue = queue.Queue()
        self.whisper_result_queue = queue.Queue()

        self.is_recording = threading.Event()
        self.threads = []
        self.vosk_last_partial_len = 0
        self.whisper_last_partial_len = 0

        self.setup_ui()

    def setup_ui(self):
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
        self.root.after(100, self.process_queues)

    def update_text_area(self, text_area, text):
        text_area.config(state='normal')
        text_area.insert(tk.END, text)
        text_area.see(tk.END)
        text_area.config(state='disabled')

    def update_partial_text_area(self, text_area, text):
        text_area.config(state='normal')
        # Delete the previous partial result
        if self.vosk_last_partial_len > 0:
            text_area.delete(f"end-{self.vosk_last_partial_len + 1}c", tk.END)
        
        text_area.insert(tk.END, text)
        self.vosk_last_partial_len = len(text)
        text_area.see(tk.END)
        text_area.config(state='disabled')

    def update_whisper_text_area(self, res_type, text):
        self.whisper_text.config(state='normal')
        if self.whisper_last_partial_len > 0:
            self.whisper_text.delete(f"end-{self.whisper_last_partial_len+1}c", tk.END)

        if res_type == 'final':
            self.whisper_text.insert(tk.END, text)
            self.whisper_last_partial_len = 0
        else: # partial
            self.whisper_text.insert(tk.END, text)
            self.whisper_last_partial_len = len(text)

        self.whisper_text.see(tk.END)
        self.whisper_text.config(state='disabled')

    def process_queues(self):
        try:
            while not self.vosk_result_queue.empty():
                res_type, res_text = self.vosk_result_queue.get_nowait()
                if res_type == 'partial':
                    # The VOSK partial result is the full partial sentence, so we replace the last one
                    self.update_partial_text_area(self.vosk_text, res_text)
                else: # final
                    # Treat last partial text as the final one, i.e. keep it - no deleting in display area
                    self.vosk_last_partial_len = 0

            while not self.llm_result_queue.empty():
                # LLM sends the full corrected text each time, so we replace.
                res = self.llm_result_queue.get_nowait()
                self.llm_text.config(state='normal')
                # self.llm_text.delete(1.0, tk.END)
                self.llm_text.insert(tk.END, res)
                self.llm_text.see(tk.END)
                self.llm_text.config(state='disabled')

            while not self.whisper_result_queue.empty():
                res_type, res_text = self.whisper_result_queue.get_nowait()
                self.update_whisper_text_area(res_type, res_text)

        except queue.Empty:
            pass
        finally:
            self.root.after(100, self.process_queues)

    def toggle_recording(self):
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
        self.threads = [
            threading.Thread(target=self.capture_audio, daemon=True),
            threading.Thread(target=self.transcribe_vosk, daemon=True),
            threading.Thread(target=self.transcribe_whisper, daemon=True),
            threading.Thread(target=self.correct_with_llm, daemon=True),
        ]
        for t in self.threads:
            t.start()

    def new_session(self):
        if self.is_recording.is_set():
            messagebox.showwarning("Recording Active", "Please stop recording before starting a new session.")
            return

        for text_widget in [self.vosk_text, self.llm_text, self.whisper_text]:
            text_widget.config(state='normal')
            text_widget.delete(1.0, tk.END)
            text_widget.config(state='disabled')

        self.vosk_last_partial_len = 0
        self.whisper_last_partial_len = 0
        # Clear queues
        for q in [self.audio_queue_vosk, self.audio_queue_whisper, self.vosk_result_queue, self.llm_result_queue, self.whisper_result_queue]:
            while not q.empty():
                q.get()

    def export_transcripts(self):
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
        if self.is_recording.is_set():
            self.is_recording.clear() # Signal threads to stop
            time.sleep(0.5) # Give threads a moment to stop
        self.root.destroy()

    # --- Worker thread functions ---

    def capture_audio(self):
        """
        Captures audio from the microphone and puts it into queues for the transcribers.
        NOTE: This is a placeholder. You need to install and import pyaudio.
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
            self.audio_queue_vosk.put(item)
            self.audio_queue_whisper.put(item)
            total_samples += len(data) // 2 # 2 bytes per sample for paInt16
        stream.stop_stream()
        stream.close()
        p.terminate()
        print("Audio capture thread stopped.")

    def transcribe_vosk(self):
        """
        Transcribes audio from its queue using Vosk.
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
                data, _ = self.audio_queue_vosk.get(timeout=1) # Timestamp not used here yet

                intermediate_result=recognizer.AcceptWaveform(data)
                partial_result = json.loads(recognizer.PartialResult())
                partial_text = partial_result.get('partial', '')
                if partial_text:
                    self.vosk_result_queue.put(('partial', partial_text + " "))

                if intermediate_result: 
                    self.vosk_result_queue.put(('final', " "))
                    # flush block intermediate final results
                    final_result = json.loads(recognizer.Result())
                    final_text = final_result.get('text', '')
                    if final_text:
                        self.llm_input_queue.put(final_text + " ")

            except queue.Empty:
                continue
        final_result = json.loads(recognizer.FinalResult())
        final_text = final_result.get('text', '')
        if final_text:
            self.vosk_result_queue.put(('final', final_text))
        print("Vosk thread stopped.")

    def transcribe_whisper(self):
        """
        Transcribes audio using Whisper with a sliding window.
        NOTE: This is a placeholder. You need to install openai-whisper.
        Now uses faster-whisper.
        """
        try:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            compute_type = "float16" if torch.cuda.is_available() else "int8"
            model = WhisperModel(WHISPER_MODEL_NAME, device=device, compute_type=compute_type)
        except Exception as e:
            self.whisper_result_queue.put(('final', f"WHISPER ERROR: Could not load model. {e}\n"))
            return

        print("Whisper thread started.")
        audio_buffer = b''
        audio_buffer_start_ts = -1
        last_process_time = time.time()
        min_silence_duration = 0.05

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
                should_process = time.time() - last_process_time > WHISPER_PROCESSING_INTERVAL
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
                    last_para_end = 0.0
                    for segment in segments:                        
                        silence_duration = segment.start - last_segment_end
                        # If there's a significant pause, consider the previous utterance final
                        if silence_duration >= min_silence_duration or segment.start > 2.0:
                            self.whisper_result_queue.put(('final', "\n" + current_utterance))
                            current_utterance = ""
                            last_para_end = segment.start
                            
                        current_utterance += segment.text
                        last_segment_end = segment.end

                    if current_utterance:
                        if is_final_run:
                            self.whisper_result_queue.put(('final', "\n" + current_utterance))
                            # we don't need keep long silence data in buffer
                            audio_buffer = b'' 
                            audio_buffer_start_ts = -1
                        else:
                            self.whisper_result_queue.put(('partial', "\n" + current_utterance))
                            audio_buffer = audio_buffer[2 * int(last_para_end * SAMPLE_RATE):]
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
        Uses a local LLM to correct grammar and punctuation.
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
        text_buffer = ""
        system_prompt = """
            You are a transcription correction assistant. You will be given a block of previously corrected text from an ongoing transcription, and a new chunk of raw, unpunctuated text that follows it.
            Your task is to:
            1.  Correct the new raw text chunk for grammar, spelling, and punctuation.
            2.  Append your corrected text to the previously corrected text you were given.
            3.  Ensure the transition between the old and new text is seamless and grammatically correct. You may need to modify the end of the previous text (e.g., change a period to a comma) to merge the new chunk correctly.
            4.  Return ONLY the complete, updated, and corrected paragraph. Do not add any commentary, preamble, or explanations.

            Example:
            - Previous Corrected Text (assistant): "Hello, my name is John."
            - New Raw Text (user): "i live in new york"
            - Your Output: "Hello, my name is John. I live in New York."
            """

        full_corrected_text = ""
        while self.is_recording.is_set() or not self.llm_input_queue.empty():
            try:
                text_buffer += self.llm_input_queue.get(timeout=1)
            except queue.Empty:
                # If recording stops and there's text left in the buffer, process it.
                if not self.is_recording.is_set() and text_buffer:
                    pass # The logic below will handle the final processing.
                else:
                    continue # Continue waiting for input

            if text_buffer:
                try:
                    completion = client.chat.completions.create(
                        model=LLM_MODEL,
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "assistant", "content": full_corrected_text},
                            {"role": "user", "content": text_buffer}
                        ],
                        temperature=0.
                    )
                    full_corrected_text = completion.choices[0].message.content.strip()
                    self.llm_result_queue.put("\n" + full_corrected_text)
                    text_buffer = "" # Clear buffer after this chunk is processed
                except Exception as e:
                    self.llm_result_queue.put(f"\nLLM API ERROR: {e}\n")

        print("LLM corrector thread stopped.")

def main():
    root = tk.Tk()
    app = ASRComparisonApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
