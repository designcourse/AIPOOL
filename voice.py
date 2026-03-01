"""Voice command listener using Silero VAD + faster-whisper.

Listens for speech via sounddevice, detects voice activity with Silero VAD,
transcribes with faster-whisper, and matches keywords to game commands.

Standalone test:  python voice.py
"""

import queue
import sys
import time
import threading
from dataclasses import dataclass
from enum import Enum

import numpy as np


class CommandType(Enum):
    FOUL = "foul"
    BALL_IN_HAND = "ball_in_hand"
    NEW_GAME = "new_game"
    UNDO = "undo"
    ANNOUNCER = "announcer"


@dataclass
class VoiceCommand:
    command: CommandType
    raw_text: str
    confidence: float


# Keyword patterns ordered by specificity (longer matches first).
_COMMAND_PATTERNS = [
    (CommandType.BALL_IN_HAND, ["ball in hand", "ballin hand", "ball and hand",
                                "balling hand"]),
    (CommandType.NEW_GAME, ["new game", "re-rack", "rerack", "re rack", "new rack"]),
    (CommandType.FOUL, ["foul", "fowl", "fow", "bow", "vow", "wow", "fal",
                        "fall", "file", "fou"]),
    (CommandType.UNDO, ["undo", "un do", "undo"]),
    (CommandType.ANNOUNCER, ["announcer on", "announcer off", "toggle announcer",
                             "voice on", "voice off", "announcer"]),
]


class VoiceCommandListener:
    """Listens for voice commands and puts them on a queue."""

    def __init__(self, command_queue, model_size="base", device="cuda", mic_device=None,
                 debug=False):
        self.command_queue = command_queue
        self.model_size = model_size
        self.device = device
        self.mic_device = mic_device  # sounddevice device index or None for default
        self.debug = debug
        self._stop_event = threading.Event()
        self._thread = None
        self._cooldowns = {}  # CommandType -> last trigger time
        self._cooldown_secs = 2.0

    def start(self):
        """Test mic and start listener thread. Returns False on failure."""
        try:
            import sounddevice as _sd
            # Quick mic test — try to record 100ms.
            _sd.rec(int(0.1 * 16000), samplerate=16000, channels=1,
                    dtype="float32", device=self.mic_device)
            _sd.wait()
        except Exception as e:
            print(f"Voice: microphone test failed: {e}")
            return False

        try:
            # Pre-load models to catch import errors early.
            self._load_models()
        except Exception as e:
            print(f"Voice: model loading failed: {e}")
            return False

        self._stop_event.clear()
        self._thread = threading.Thread(target=self._listener_loop, daemon=True)
        self._thread.start()
        print("Voice: listener started")
        return True

    def stop(self):
        """Signal thread to exit and wait."""
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        print("Voice: listener stopped")

    def _load_models(self):
        """Load Silero VAD and faster-whisper models."""
        import torch
        self._vad_model, self._vad_utils = torch.hub.load(
            "snakers4/silero-vad", "silero_vad", trust_repo=True,
            onnx=True
        )
        (self._get_speech_timestamps, _, self._read_audio,
         *_rest) = self._vad_utils

        from faster_whisper import WhisperModel
        # CTranslate2 needs its own CUDA libs (cublas); use CPU for
        # transcription — base model on 1-2s clips is near-instant.
        self._whisper = WhisperModel(
            self.model_size, device="cpu", compute_type="int8"
        )
        # Bias Whisper toward our expected vocabulary.
        self._whisper_prompt = (
            "foul, ball in hand, new game, undo, re-rack, scratch, pool, billiards, "
            "announcer, announcer on, announcer off, voice on, voice off"
        )

    def _listener_loop(self):
        """Main loop: capture audio chunks, detect speech, transcribe."""
        import sounddevice as _sd
        import torch

        sample_rate = 16000
        # Silero VAD requires exactly 512 samples (32ms) at 16kHz.
        chunk_samples = 512
        chunk_ms = chunk_samples * 1000 // sample_rate  # 32ms
        silence_limit_ms = 448  # ~450ms
        silence_chunks = silence_limit_ms // chunk_ms
        min_speech_ms = 192
        min_speech_chunks = min_speech_ms // chunk_ms

        audio_q = queue.Queue()

        def audio_callback(indata, frames, time_info, status):
            audio_q.put(indata[:, 0].copy())

        try:
            stream = _sd.InputStream(
                samplerate=sample_rate,
                channels=1,
                dtype="float32",
                blocksize=chunk_samples,
                device=self.mic_device,
                callback=audio_callback,
            )
            stream.start()
        except Exception as e:
            print(f"Voice: audio stream failed: {e}")
            return

        speech_buffer = []
        silence_count = 0
        in_speech = False

        try:
            while not self._stop_event.is_set():
                try:
                    chunk = audio_q.get(timeout=0.1)
                except queue.Empty:
                    continue

                # Run VAD on this chunk.
                chunk_tensor = torch.from_numpy(chunk)
                try:
                    speech_prob = self._vad_model(
                        chunk_tensor, sample_rate
                    ).item()
                except Exception as e:
                    if self.debug:
                        print(f"  [VAD] error: {e}")
                    continue

                is_speech = speech_prob > 0.5

                if self.debug and is_speech:
                    print(f"  [VAD] speech_prob={speech_prob:.2f} chunks={len(speech_buffer)}")

                if is_speech:
                    speech_buffer.append(chunk)
                    silence_count = 0
                    in_speech = True
                elif in_speech:
                    speech_buffer.append(chunk)
                    silence_count += 1
                    if silence_count >= silence_chunks:
                        # End of speech — transcribe if long enough.
                        if len(speech_buffer) >= min_speech_chunks:
                            duration_ms = len(speech_buffer) * chunk_ms
                            if self.debug:
                                print(f"  [VAD] speech ended, {duration_ms}ms, transcribing...")
                            audio_data = np.concatenate(speech_buffer)
                            self._transcribe_and_match(audio_data)
                        elif self.debug:
                            print(f"  [VAD] speech too short ({len(speech_buffer)} chunks), discarded")
                        speech_buffer = []
                        silence_count = 0
                        in_speech = False
        finally:
            stream.stop()
            stream.close()

    def _transcribe_and_match(self, audio_data):
        """Transcribe audio and match against command patterns."""
        try:
            segments, info = self._whisper.transcribe(
                audio_data,
                language="en",
                beam_size=5,
                vad_filter=False,
                initial_prompt=self._whisper_prompt,
            )
            text = " ".join(seg.text for seg in segments).strip().lower()
        except Exception as e:
            print(f"Voice: transcription error: {e}")
            return

        if self.debug:
            print(f"  [STT] \"{text}\"")

        if not text:
            return

        cmd = self._match_command(text)
        if cmd is None:
            if self.debug:
                print(f"  [MATCH] no command match")
            return

        # Check cooldown.
        now = time.time()
        last = self._cooldowns.get(cmd, 0)
        if now - last < self._cooldown_secs:
            return

        self._cooldowns[cmd] = now
        voice_cmd = VoiceCommand(
            command=cmd,
            raw_text=text,
            confidence=1.0,
        )
        self.command_queue.put(voice_cmd)

    @staticmethod
    def _match_command(text):
        """Match transcribed text against command patterns."""
        for cmd_type, patterns in _COMMAND_PATTERNS:
            for pattern in patterns:
                if pattern in text:
                    return cmd_type
        return None


def _standalone_test():
    """Run voice listener in standalone mode for testing."""
    import argparse
    parser = argparse.ArgumentParser(description="Voice command test")
    parser.add_argument("--mic", type=int, default=None,
                        help="Audio input device index (run --list-devices to see options)")
    parser.add_argument("--list-devices", action="store_true",
                        help="List audio input devices and exit")
    parser.add_argument("--debug", action="store_true",
                        help="Show VAD and transcription debug output")
    args = parser.parse_args()

    if args.list_devices:
        import sounddevice as _sd
        print("Audio input devices:")
        for i, dev in enumerate(_sd.query_devices()):
            if dev["max_input_channels"] > 0:
                default = " (DEFAULT)" if i == _sd.default.device[0] else ""
                print(f"  {i}: {dev['name']}{default}")
        return

    print("Voice command test mode. Speak commands: foul, ball in hand, new game, undo")
    if args.mic is not None:
        import sounddevice as _sd
        dev_name = _sd.query_devices(args.mic)["name"]
        print(f"Using mic: [{args.mic}] {dev_name}")
    else:
        print("Using default mic (pass --mic N to change, --list-devices to see options)")
    print("Press Ctrl+C to quit.\n")

    q = queue.Queue()
    listener = VoiceCommandListener(q, model_size="base", device="cuda",
                                    mic_device=args.mic, debug=args.debug)

    if not listener.start():
        print("Failed to start voice listener.")
        sys.exit(1)

    try:
        while True:
            try:
                cmd = q.get(timeout=0.5)
                print(f"  >> {cmd.command.value}: \"{cmd.raw_text}\"")
            except queue.Empty:
                pass
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        listener.stop()


if __name__ == "__main__":
    _standalone_test()
