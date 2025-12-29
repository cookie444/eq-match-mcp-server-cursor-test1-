# EQ Matching MCP Server

An agentic AI system that iteratively applies 31-band graphic EQ to a music track based on a reference track's frequency profile.

## Features

- 🤖 **AI-Powered Decisions**: Uses GPT-4 to make strategic EQ adjustments
- 🎵 **31-Band Graphic EQ**: ISO standard frequency bands (20Hz - 20kHz)
- 🔄 **Iterative Refinement**: Up to 100 iterations with adaptive learning rate
- 📊 **Smart Matching**: Targets 90% similarity (within 10%)
- 🎚️ **Adaptive Learning**: Starts aggressive (70% adjustment), tapers to conservative (10%)
- 🌊 **Smoothing**: Gaussian smoothing between bands to prevent artifacts
- 🔊 **Phase-Aware**: Allows phase shifts for maximum audio clarity
- 📝 **Detailed Feedback**: Text output showing progress and AI reasoning after each iteration
- 🎧 **Multiple Formats**: Supports WAV, FLAC, MP3, and other formats for input (outputs WAV)

## Installation

1. Install Python 3.8 or higher
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Set up OpenAI API (for AI decision layer):
   ```bash
   export OPENAI_API_KEY="your-api-key-here"
   ```
   
   Or disable AI and use mechanical fallback:
   ```bash
   export EQ_AI_ENABLED="false"
   ```

## Usage

### MCP Protocol Mode

The server communicates via JSON-RPC over stdin/stdout:

```bash
python eq_match_mcp_server.py
```

### Example MCP Request

**Process a track with reference:**
```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "method": "tools/call",
  "params": {
    "name": "process_track_with_reference",
    "arguments": {
      "target_path": "my_track.wav",
      "reference_path": "reference_track.flac",
      "output_path": "my_track_processed.wav"
    }
  }
}
```

**Analyze audio spectrum:**
```json
{
  "jsonrpc": "2.0",
  "id": 2,
  "method": "tools/call",
  "params": {
    "name": "analyze_audio_spectrum",
    "arguments": {
      "audio_path": "my_track.flac"
    }
  }
}
```

### Supported Audio Formats

**Input formats** (target and reference):
- WAV
- FLAC
- MP3
- Any format supported by librosa (OGG, M4A, etc.)

**Output format**:
- WAV (44.1kHz, 16-bit)

All input files are automatically converted to 44.1kHz mono for processing.

## How It Works

### Agentic AI Decision Layer

The system uses GPT-4 to make strategic decisions at each iteration:

1. **AI Analysis**: The AI receives:
   - Current similarity percentage
   - Frequency spectrum differences
   - Current EQ settings
   - Iteration progress
   - Previous feedback history

2. **Strategic Decisions**: The AI decides:
   - Which frequency bands to prioritize
   - How aggressive to be (based on iteration stage)
   - Which bands to leave alone (to avoid artifacts)
   - Musical balance considerations (bass/mids/highs)

3. **Reasoning**: The AI explains its decisions in the feedback log

### Iterative Process

1. **Analysis**: Analyzes both reference and target tracks using 31-band FFT
2. **Initial Comparison**: Calculates similarity percentage
3. **Iterative Refinement**:
   - **AI makes strategic decision** about which bands to adjust and how much
   - Applies adaptive learning rate (aggressive → conservative)
   - Applies EQ with smoothing
   - Re-analyzes and compares
   - Outputs feedback text with AI reasoning
   - Repeats until 90% similarity or 100 iterations

### 31-Band EQ Frequencies

20, 25, 31.5, 40, 50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630, 800, 1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000, 6300, 8000, 10000, 12500, 16000, 20000 Hz

### Adaptive Learning Rate

- **Iteration 1**: 70% of calculated adjustment (aggressive)
- **Iteration 50**: ~40% of calculated adjustment
- **Iteration 100**: 10% of calculated adjustment (conservative)

This prevents overshooting and allows fine-tuning as it approaches the target.

### Output Format

The server returns:
- Success status
- Number of iterations performed
- Final similarity percentage
- Output file path
- Complete feedback log (text)
- Final EQ settings for all 31 bands

## Example Feedback Output

```
Iteration 1: Similarity 45.2%
  AI Decision: Focusing on bass frequencies first as they have the largest gaps. Boosting 63Hz and 125Hz to establish foundation, while being cautious with 4kHz to avoid harshness. | Priorities: 63Hz, 125Hz, 200Hz
  Adjusting: 63Hz (+2.1dB), 125Hz (+1.8dB), 4kHz (-1.2dB)
  Progress: 45.2% → Target: 90%

Iteration 2: Similarity 58.7%
  AI Decision: Bass is improving. Now focusing on mid-range balance. Fine-tuning 63Hz and addressing 4kHz more carefully to maintain clarity. | Priorities: 4kHz, 1kHz, 2kHz
  Adjusting: 63Hz (+0.5dB), 4kHz (-0.3dB)
  Progress: 58.7% → Target: 90%

...

Iteration 23: Similarity 91.5% - TARGET REACHED!
```

## Technical Details

- **Sample Rate**: Standardized to 44.1kHz
- **EQ Range**: ±12dB per band
- **Smoothing**: Gaussian filter (sigma=0.8) applied to EQ curve
- **Phase**: Phase shifts allowed for clarity
- **Clipping Prevention**: Automatic gain reduction if output exceeds 0.99

## Requirements

- Python 3.8+
- numpy
- librosa
- soundfile
- scipy
- openai (for AI decision layer)

## Configuration

### Environment Variables

- `OPENAI_API_KEY`: Your OpenAI API key (required for AI mode)
- `OPENAI_MODEL`: Model to use (default: `gpt-4o-mini` for cost efficiency)
- `EQ_AI_ENABLED`: Enable/disable AI (`true`/`false`, default: `true`)

If AI is disabled or unavailable, the system falls back to mechanical adjustment calculations.

## License

MIT

