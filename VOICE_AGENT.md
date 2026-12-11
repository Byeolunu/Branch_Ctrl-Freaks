# Separate voice agent

`src/vericlaim/agents/voice_agent.py` is independent of the image agent. It uses faster-whisper for local speech-to-text, then extracts conservative candidate dates, times, event-type hints, injury mentions, named locations, vehicle identifiers and reported missing repair estimates from the transcript. Each extracted candidate points to the transcript segment and its time range.

The parser does not infer that an injury did not happen merely because no injury word was found. Its location, vehicle and missing-document values are candidate matches, not verified facts. The speaker's report that a document is missing must be checked against the actual claim attachments. The transcript and candidates are reviewable evidence; verify them against the original audio before downstream use. There are no audio examples in the repository, so use a synthetic recording for the demo.

## Install and run

Install the optional local transcription dependency:

```powershell
python -m pip install -r requirements-voice.txt
```

Run on a recording (CPU is the default to avoid using the image-training GPU):

```powershell
python -m vericlaim.agents.voice_agent --audio path/to/claim-audio.wav --language fr
```

For automatic language detection, omit `--language`. Output is saved as `results/voice-agent/<audio-name>.voice.json`. First use downloads the selected Whisper model. `faster-whisper` exposes timestamped segments and supports CPU int8 inference in its [official README](https://github.com/SYSTRAN/faster-whisper/blob/master/README.md).

Test the rule-based candidate extraction without installing the model:

```powershell
python -m unittest tests.test_voice_agent -v
```
