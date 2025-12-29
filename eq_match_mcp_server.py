#!/usr/bin/env python3
"""
EQ Matching MCP Server
An agentic AI system that applies EQ to a music track based on a reference track.
Uses iterative refinement with 31-band graphic EQ.
"""

import json
import sys
import os
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import librosa
import soundfile as sf
from scipy import signal
from scipy.ndimage import gaussian_filter1d

# AI/LLM imports
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    print("Warning: OpenAI not available. Install with: pip install openai", file=sys.stderr)

# 31-band ISO standard graphic EQ frequencies (Hz)
EQ_31_BANDS = [
    20, 25, 31.5, 40, 50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500,
    630, 800, 1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000, 6300, 8000,
    10000, 12500, 16000, 20000
]

SAMPLE_RATE = 44100
MAX_ITERATIONS = 100
TARGET_SIMILARITY = 90.0  # 90% = within 10% of reference (reverted to original)
MAX_EQ_GAIN = 12.0  # Maximum ±12dB per band
MIN_EQ_GAIN = -12.0

# AI Configuration
AI_ENABLED = os.getenv("EQ_AI_ENABLED", "true").lower() == "true"
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")  # Use mini for cost efficiency


def analyze_31band_spectrum(audio: np.ndarray, sr: int) -> np.ndarray:
    """
    Analyze audio and return 31-band frequency spectrum.
    Returns array of 31 values representing energy in each band.
    """
    # Compute FFT
    fft = np.fft.rfft(audio)
    freqs = np.fft.rfftfreq(len(audio), 1/sr)
    magnitude = np.abs(fft)
    
    # Convert to dB
    magnitude_db = 20 * np.log10(magnitude + 1e-10)
    
    # Calculate energy in each EQ band
    band_energies = np.zeros(len(EQ_31_BANDS))
    
    for i, center_freq in enumerate(EQ_31_BANDS):
        # Define band edges (octave spacing for most bands)
        if i == 0:
            low_freq = 0
        else:
            low_freq = np.sqrt(EQ_31_BANDS[i-1] * center_freq)
        
        if i == len(EQ_31_BANDS) - 1:
            high_freq = sr / 2
        else:
            high_freq = np.sqrt(center_freq * EQ_31_BANDS[i+1])
        
        # Find frequencies in this band
        mask = (freqs >= low_freq) & (freqs < high_freq)
        if np.any(mask):
            # Average energy in this band
            band_energies[i] = np.mean(magnitude_db[mask])
        else:
            band_energies[i] = -np.inf
    
    return band_energies


def apply_eq_to_audio(audio: np.ndarray, eq_gains: np.ndarray, sr: int, smoothing: bool = True) -> np.ndarray:
    """
    Apply 31-band EQ to audio using FFT-based filtering.
    Allows phase shifts for maximum clarity.
    """
    if smoothing:
        eq_gains = gaussian_filter1d(eq_gains, sigma=0.8)
    
    # Convert to linear gain
    linear_gains = 10 ** (eq_gains / 20.0)
    
    # Compute FFT
    fft = np.fft.rfft(audio)
    freqs = np.fft.rfftfreq(len(audio), 1/sr)
    
    # Create frequency response curve
    freq_response = np.ones_like(freqs)
    
    # Interpolate EQ gains across frequency spectrum
    for i, center_freq in enumerate(EQ_31_BANDS):
        # Define band edges (1/3 octave spacing)
        if i == 0:
            low_freq = 0
        else:
            low_freq = np.sqrt(EQ_31_BANDS[i-1] * center_freq)
        
        if i == len(EQ_31_BANDS) - 1:
            high_freq = sr / 2
        else:
            high_freq = np.sqrt(center_freq * EQ_31_BANDS[i+1])
        
        # Find frequencies in this band
        mask = (freqs >= low_freq) & (freqs < high_freq)
        
        if np.any(mask):
            # Create smooth transition at band edges
            transition_ratio = 0.15  # 15% of band width for transition
            transition_width = (high_freq - low_freq) * transition_ratio
            
            for j in np.where(mask)[0]:
                freq = freqs[j]
                
                # Calculate transition factor (0 to 1)
                if freq < low_freq + transition_width:
                    # Rising edge
                    factor = (freq - low_freq) / transition_width
                    factor = np.clip(factor, 0, 1)
                elif freq > high_freq - transition_width:
                    # Falling edge
                    factor = (high_freq - freq) / transition_width
                    factor = np.clip(factor, 0, 1)
                else:
                    # Full gain in center
                    factor = 1.0
                
                # Blend between current response and target gain
                current_gain = freq_response[j]
                target_gain = linear_gains[i]
                freq_response[j] = current_gain + (target_gain - current_gain) * factor
    
    # Apply frequency response (allows phase shifts)
    fft_filtered = fft * freq_response
    
    # Convert back to time domain
    audio_filtered = np.fft.irfft(fft_filtered, n=len(audio))
    
    # Ensure same length
    if len(audio_filtered) != len(audio):
        audio_filtered = audio_filtered[:len(audio)]
    
    return audio_filtered


def calculate_similarity(spectrum1: np.ndarray, spectrum2: np.ndarray) -> float:
    """
    Calculate similarity percentage between two 31-band spectra.
    Returns value between 0-100%.
    """
    # Normalize spectra to 0-1 range
    s1_norm = (spectrum1 - np.min(spectrum1)) / (np.max(spectrum1) - np.min(spectrum1) + 1e-10)
    s2_norm = (spectrum2 - np.min(spectrum2)) / (np.max(spectrum2) - np.min(spectrum2) + 1e-10)
    
    # Calculate correlation coefficient
    correlation = np.corrcoef(s1_norm, s2_norm)[0, 1]
    
    # Convert to percentage (correlation ranges from -1 to 1, we want 0-100%)
    similarity = ((correlation + 1) / 2) * 100
    
    return max(0, min(100, similarity))  # Clamp to 0-100


def calculate_band_adjustments(
    target_spectrum: np.ndarray,
    reference_spectrum: np.ndarray,
    current_eq: np.ndarray,
    iteration: int,
    max_iterations: int
) -> np.ndarray:
    """
    Calculate EQ adjustments needed (fallback mechanical method).
    Uses adaptive learning rate: aggressive initially, then tapers down.
    """
    # Calculate difference in dB
    difference = reference_spectrum - target_spectrum
    
    # Adaptive learning rate: starts at 0.7 (aggressive), tapers to 0.1 (conservative)
    progress = iteration / max_iterations
    learning_rate = 0.7 * (1 - progress * 0.86) + 0.1  # 0.7 -> 0.1
    
    # Calculate adjustments
    adjustments = difference * learning_rate
    
    # Apply to current EQ state
    new_eq = current_eq + adjustments
    
    # Clamp to ±12dB
    new_eq = np.clip(new_eq, MIN_EQ_GAIN, MAX_EQ_GAIN)
    
    return new_eq


def ai_make_eq_decision(
    target_spectrum: np.ndarray,
    reference_spectrum: np.ndarray,
    current_eq: np.ndarray,
    similarity: float,
    iteration: int,
    max_iterations: int,
    previous_feedback: List[str]
) -> Tuple[np.ndarray, str]:
    """
    Use AI to make strategic EQ adjustment decisions.
    Returns: (new_eq_array, reasoning_text)
    """
    if not AI_ENABLED or not OPENAI_AVAILABLE or not OPENAI_API_KEY:
        # Fallback to mechanical method
        new_eq = calculate_band_adjustments(
            target_spectrum, reference_spectrum, current_eq, iteration, max_iterations
        )
        return new_eq, "Using mechanical adjustment (AI not available)"
    
    try:
        client = OpenAI(api_key=OPENAI_API_KEY)
        
        # Prepare data for AI
        band_differences = reference_spectrum - target_spectrum
        current_eq_list = current_eq.tolist()
        differences_list = band_differences.tolist()
        
        # Create frequency labels
        freq_labels = [f"{freq}Hz" for freq in EQ_31_BANDS]
        
        # Build context for AI
        progress_pct = (iteration / max_iterations) * 100
        remaining_iterations = max_iterations - iteration
        
        # Identify biggest gaps
        gap_indices = np.argsort(np.abs(band_differences))[-5:][::-1]  # Top 5 gaps
        biggest_gaps = [
            f"{freq_labels[i]}: {band_differences[i]:.2f}dB gap"
            for i in gap_indices
        ]
        
        prompt = f"""You are an expert audio engineer making EQ adjustments to match a target track to a reference track.

Current Situation:
- Iteration: {iteration}/{max_iterations} ({progress_pct:.1f}% complete)
- Current Similarity: {similarity:.1f}% (Target: {TARGET_SIMILARITY}%)
- Remaining iterations: {remaining_iterations}

31-Band Frequency Analysis:
The biggest gaps between target and reference are:
{chr(10).join(biggest_gaps)}

Current EQ Settings (31 bands, ±12dB range):
{json.dumps(dict(zip(freq_labels, [f"{g:.2f}dB" for g in current_eq])), indent=2)}

Required Adjustments Needed (difference in dB):
{json.dumps(dict(zip(freq_labels, [f"{d:.2f}dB" for d in differences_list])), indent=2)}

Your Task:
1. Analyze which frequency bands need the most attention
2. Decide which bands to prioritize (don't adjust all at once - be strategic)
3. Determine appropriate adjustment amounts considering:
   - Early iterations ({iteration <= 20}): Can be more aggressive (up to 70% of needed adjustment)
   - Mid iterations ({20 < iteration <= 60}): Moderate adjustments (30-50% of needed)
   - Late iterations ({iteration > 60}): Fine-tuning only (10-20% of needed)
4. Consider audio quality: avoid harsh boosts in sensitive ranges (2-5kHz can sound harsh)
5. Think about musical balance: prioritize bass/mids/highs based on what's most off

Respond with a JSON object containing:
{{
  "reasoning": "Your strategic reasoning (2-3 sentences)",
  "priorities": ["list", "of", "frequency", "bands", "to", "focus", "on"],
  "adjustments": {{
    "20Hz": 0.0,
    "25Hz": 0.0,
    ... (all 31 bands with adjustment amounts in dB, 0.0 if no change)
  }},
  "learning_rate_multiplier": 0.5  // Multiplier for base learning rate (0.1 to 1.0)
}}

Be strategic and musical in your decisions."""

        response = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "You are an expert audio engineer specializing in EQ matching. Make strategic, musical decisions about frequency adjustments."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.3,  # Lower temperature for more consistent technical decisions
            response_format={"type": "json_object"}
        )
        
        ai_response = json.loads(response.choices[0].message.content)
        
        # Extract adjustments
        adjustments_dict = ai_response.get("adjustments", {})
        reasoning = ai_response.get("reasoning", "No reasoning provided")
        priorities = ai_response.get("priorities", [])
        learning_rate_mult = ai_response.get("learning_rate_multiplier", 0.5)
        
        # Convert adjustments to array
        adjustments = np.array([
            adjustments_dict.get(f"{freq}Hz", 0.0) for freq in EQ_31_BANDS
        ])
        
        # Apply learning rate multiplier to base adaptive rate
        progress = iteration / max_iterations
        base_learning_rate = 0.7 * (1 - progress * 0.86) + 0.1
        final_learning_rate = base_learning_rate * learning_rate_mult
        
        adjustments = adjustments * final_learning_rate
        
        # Apply to current EQ
        new_eq = current_eq + adjustments
        
        # Clamp to ±12dB
        new_eq = np.clip(new_eq, MIN_EQ_GAIN, MAX_EQ_GAIN)
        
        # Build reasoning text
        reasoning_text = f"AI Decision: {reasoning}"
        if priorities:
            reasoning_text += f" | Priorities: {', '.join(priorities[:3])}"
        
        return new_eq, reasoning_text
        
    except Exception as e:
        # Fallback to mechanical method on error
        print(f"AI decision failed: {e}, using fallback", file=sys.stderr)
        new_eq = calculate_band_adjustments(
            target_spectrum, reference_spectrum, current_eq, iteration, max_iterations
        )
        return new_eq, f"AI error, using mechanical method: {str(e)}"


def process_track_with_reference(
    target_path: str,
    reference_path: str,
    output_path: str
) -> Dict[str, Any]:
    """
    Main processing function: iteratively match target to reference.
    """
    feedback_log = []
    
    # Load audio files
    print(f"[STATUS] Loading target file: {target_path}...", file=sys.stderr, flush=True)
    try:
        target_audio, _ = librosa.load(target_path, sr=SAMPLE_RATE, mono=True)
        print(f"[STATUS] Target loaded: {len(target_audio)/SAMPLE_RATE:.2f} seconds", file=sys.stderr, flush=True)
    except Exception as e:
        return {"error": f"Failed to load target file: {str(e)}"}
    
    print(f"[STATUS] Loading reference file: {reference_path}...", file=sys.stderr, flush=True)
    try:
        reference_audio, _ = librosa.load(reference_path, sr=SAMPLE_RATE, mono=True)
        print(f"[STATUS] Reference loaded: {len(reference_audio)/SAMPLE_RATE:.2f} seconds", file=sys.stderr, flush=True)
    except Exception as e:
        return {"error": f"Failed to load reference file: {str(e)}"}
    
    # Analyze reference spectrum
    print(f"[STATUS] Analyzing reference track spectrum (31-band)...", file=sys.stderr, flush=True)
    reference_spectrum = analyze_31band_spectrum(reference_audio, SAMPLE_RATE)
    print(f"[STATUS] Reference spectrum analyzed.", file=sys.stderr, flush=True)
    
    # Initialize EQ state (all bands at 0dB)
    current_eq = np.zeros(31)
    processed_audio = target_audio.copy()
    
    # Iterative refinement
    print(f"[STATUS] Starting iterative refinement (target: {TARGET_SIMILARITY}%)...", file=sys.stderr, flush=True)
    
    for iteration in range(1, MAX_ITERATIONS + 1):
        # Analyze current processed audio
        print(f"[STATUS] Iteration {iteration}/{MAX_ITERATIONS}: Analyzing current spectrum...", file=sys.stderr, flush=True)
        current_spectrum = analyze_31band_spectrum(processed_audio, SAMPLE_RATE)
        
        # Calculate similarity
        similarity = calculate_similarity(current_spectrum, reference_spectrum)
        print(f"[STATUS] Iteration {iteration}: Current similarity = {similarity:.1f}%", file=sys.stderr, flush=True)
        
        # Check if we've reached target
        if similarity >= TARGET_SIMILARITY:
            feedback_log.append(
                f"Iteration {iteration}: Similarity {similarity:.1f}% - TARGET REACHED!"
            )
            print(f"[STATUS] Target reached! Stopping at iteration {iteration}.", file=sys.stderr, flush=True)
            break
        
        # AI makes strategic decision about adjustments
        print(f"[STATUS] Iteration {iteration}: Consulting AI for strategic adjustments...", file=sys.stderr, flush=True)
        new_eq, ai_reasoning = ai_make_eq_decision(
            current_spectrum,
            reference_spectrum,
            current_eq,
            similarity,
            iteration,
            MAX_ITERATIONS,
            feedback_log[-5:] if feedback_log else []  # Last 5 feedback entries for context
        )
        print(f"[STATUS] Iteration {iteration}: AI decision received.", file=sys.stderr, flush=True)
        
        # Find which bands changed significantly
        eq_changes = new_eq - current_eq
        significant_changes = np.where(np.abs(eq_changes) > 0.1)[0]
        
        # Generate feedback
        feedback_parts = [f"Iteration {iteration}: Similarity {similarity:.1f}%"]
        
        # Add AI reasoning
        if AI_ENABLED and "AI Decision" in ai_reasoning:
            feedback_parts.append(f"  {ai_reasoning}")
        
        if len(significant_changes) > 0:
            adjustments_text = []
            for band_idx in significant_changes[:5]:  # Show top 5 changes
                change = eq_changes[band_idx]
                freq = EQ_31_BANDS[band_idx]
                if change > 0:
                    adjustments_text.append(f"{freq}Hz (+{change:.2f}dB)")
                else:
                    adjustments_text.append(f"{freq}Hz ({change:.2f}dB)")
            
            if adjustments_text:
                feedback_parts.append(f"  Adjusting: {', '.join(adjustments_text)}")
        
        feedback_parts.append(f"  Progress: {similarity:.1f}% → Target: {TARGET_SIMILARITY}%")
        feedback_text = "\n".join(feedback_parts)
        feedback_log.append(feedback_text)
        
        # Update EQ
        current_eq = new_eq
        
        # Apply EQ to original target (always start from original)
        print(f"[STATUS] Iteration {iteration}: Applying EQ adjustments...", file=sys.stderr, flush=True)
        processed_audio = apply_eq_to_audio(target_audio, current_eq, SAMPLE_RATE, smoothing=True)
        
        # Prevent clipping - normalize if needed
        max_val = np.max(np.abs(processed_audio))
        if max_val > 0.99:
            print(f"[STATUS] Iteration {iteration}: Preventing clipping (max: {max_val:.3f})...", file=sys.stderr, flush=True)
            # Normalize to prevent clipping, but preserve relative levels
            processed_audio = processed_audio / max_val * 0.99
        elif max_val > 0.95:
            # Soft limiting for values close to clipping
            print(f"[STATUS] Iteration {iteration}: Soft limiting (max: {max_val:.3f})...", file=sys.stderr, flush=True)
            processed_audio = processed_audio / max_val * 0.95
    
    # Final analysis
    print(f"[STATUS] Performing final analysis...", file=sys.stderr, flush=True)
    final_spectrum = analyze_31band_spectrum(processed_audio, SAMPLE_RATE)
    final_similarity = calculate_similarity(final_spectrum, reference_spectrum)
    
    # Save processed audio
    print(f"[STATUS] Saving processed audio to: {output_path}...", file=sys.stderr, flush=True)
    try:
        sf.write(output_path, processed_audio, SAMPLE_RATE)
        print(f"[STATUS] File saved successfully!", file=sys.stderr, flush=True)
    except Exception as e:
        return {"error": f"Failed to save output file: {str(e)}"}
    
    # Create EQ settings dict
    eq_settings = {f"{freq}Hz": float(gain) for freq, gain in zip(EQ_31_BANDS, current_eq)}
    
    return {
        "success": True,
        "iterations": iteration,
        "final_similarity": float(final_similarity),
        "output_file": output_path,
        "feedback_log": feedback_log,
        "final_eq_settings": eq_settings
    }


def handle_request(method: str, params: Optional[Dict] = None) -> Dict[str, Any]:
    """Handle incoming MCP requests."""
    params = params or {}
    
    if method == "tools/list":
        return {
            "tools": [
                {
                    "name": "process_track_with_reference",
                    "description": "Iteratively apply EQ to a target track to match a reference track's frequency profile",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "target_path": {
                                "type": "string",
                                "description": "Path to the target audio file (WAV, FLAC, MP3, or other formats supported by librosa)"
                            },
                            "reference_path": {
                                "type": "string",
                                "description": "Path to the reference audio file (WAV, FLAC, MP3, or other formats supported by librosa)"
                            },
                            "output_path": {
                                "type": "string",
                                "description": "Path where the processed audio file will be saved (WAV format)"
                            }
                        },
                        "required": ["target_path", "reference_path", "output_path"]
                    }
                },
                {
                    "name": "analyze_audio_spectrum",
                    "description": "Analyze an audio file and return its 31-band frequency spectrum",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "audio_path": {
                                "type": "string",
                                "description": "Path to the audio file to analyze (WAV, FLAC, MP3, or other formats supported by librosa)"
                            }
                        },
                        "required": ["audio_path"]
                    }
                }
            ]
        }
    
    elif method == "tools/call":
        tool_name = params.get("name")
        arguments = params.get("arguments", {})
        
        if tool_name == "process_track_with_reference":
            target_path = arguments.get("target_path")
            reference_path = arguments.get("reference_path")
            output_path = arguments.get("output_path")
            
            if not all([target_path, reference_path, output_path]):
                return {"error": "Missing required parameters: target_path, reference_path, output_path"}
            
            result = process_track_with_reference(target_path, reference_path, output_path)
            
            if "error" in result:
                return {"error": result["error"]}
            
            # Format response with feedback
            feedback_text = "\n".join(result["feedback_log"])
            
            return {
                "content": [
                    {
                        "type": "text",
                        "text": f"""EQ Matching Complete!

Iterations: {result['iterations']}
Final Similarity: {result['final_similarity']:.1f}%
Output File: {result['output_file']}

Processing Log:
{feedback_text}

Final EQ Settings (31 bands):
{json.dumps(result['final_eq_settings'], indent=2)}
"""
                    }
                ]
            }
        
        elif tool_name == "analyze_audio_spectrum":
            audio_path = arguments.get("audio_path")
            if not audio_path:
                return {"error": "Missing required parameter: audio_path"}
            
            try:
                audio, _ = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
                spectrum = analyze_31band_spectrum(audio, SAMPLE_RATE)
                
                spectrum_dict = {f"{freq}Hz": float(energy) for freq, energy in zip(EQ_31_BANDS, spectrum)}
                
                return {
                    "content": [
                        {
                            "type": "text",
                            "text": f"31-Band Frequency Spectrum:\n{json.dumps(spectrum_dict, indent=2)}"
                        }
                    ]
                }
            except Exception as e:
                return {"error": f"Failed to analyze audio: {str(e)}"}
        
        else:
            return {"error": f"Unknown tool: {tool_name}"}
    
    else:
        return {"error": f"Unknown method: {method}"}


def main():
    """Main MCP server loop - reads from stdin, writes to stdout."""
    for line in sys.stdin:
        try:
            request = json.loads(line.strip())
            
            method = request.get("method", "")
            params = request.get("params", {})
            request_id = request.get("id")
            
            response = handle_request(method, params)
            
            # Format as MCP response
            mcp_response = {
                "jsonrpc": "2.0",
                "id": request_id,
                **response
            }
            
            print(json.dumps(mcp_response), flush=True)
            
        except json.JSONDecodeError:
            error_response = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {
                    "code": -32700,
                    "message": "Parse error"
                }
            }
            print(json.dumps(error_response), flush=True)
        except Exception as e:
            error_response = {
                "jsonrpc": "2.0",
                "id": request.get("id") if 'request' in locals() else None,
                "error": {
                    "code": -32603,
                    "message": str(e)
                }
            }
            print(json.dumps(error_response), flush=True)


if __name__ == "__main__":
    main()

