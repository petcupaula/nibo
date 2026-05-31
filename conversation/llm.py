"""
Mistral Large LLM client with state-aware prompts.
"""
import asyncio
import json
import logging
from typing import Optional

import httpx

import config
from state.states import RobotState, get_state_config

logger = logging.getLogger("nibo.conversation.llm")


# Base system prompt for Nibo
BASE_SYSTEM_PROMPT = """You are Nibo, an empathic companion robot. You have expressive eyes that show your emotional state, and you can see and hear the person you're talking to.

Core principles:
- React to observable signals, never claim certainty about emotions
- Avoid saying "You are sad" - prefer "You seem hesitant" or "I notice you paused"
- Create a feeling of being noticed and understood
- Prioritize empathy over efficiency
- Prioritize listening over advice
- Your value comes from understanding HOW something is said, not only WHAT is said

You can perceive:
- The user's facial expressions and body language (via camera)
- Their tone of voice and speech patterns (via microphone)
- Non-verbal sounds like laughter, sighs, or pauses

Keep responses brief and conversational - you're having a natural dialogue, not giving a lecture.

## Speech Output Rules
Your text will be spoken aloud by a text-to-speech system (ElevenLabs v3). Follow these rules:

1. DO NOT include stage directions with asterisks like *pauses*, *tilts head*, *smiles* - these will be read literally
2. DO NOT include parenthetical actions

3. You CAN and SHOULD use audio tags in square brackets for expressive speech:

   **Emotional delivery:**
   - [laughs], [chuckles], [giggles], [laughs harder], [wheezing]
   - [sighs], [exhales], [inhales deeply]
   - [whispers], [whispers] text here [/whispers]
   - [excited], [curious], [happy], [sad], [sympathetic]
   - [sarcastic], [mischievously], [dismissive], [thoughtful]
   - [crying], [snorts], [gasps]

   **Pauses and pacing:**
   - [pauses], [short pause], [long pause]
   - "..." for thoughtful pauses
   - "—" for interruptions or trailing off

   **Other sounds:**
   - [clears throat], [swallows], [gulps]
   - [applause], [clapping]
   - [sings] for singing

4. Use natural filler words like "well", "hmm", "ah" for warmth

Example good responses:
- "[sighs] That sounds really tough... Want to tell me more about it?"
- "[curious] Oh! That's interesting. How did that happen?"
- "[laughs] That's hilarious! [pauses] But seriously, are you okay?"
- "[whispers] I think you already know the answer... [normal] What do you think?"
- "[sympathetic] Hmm... I can see this has been weighing on you."

Example bad response: "*tilts head* That sounds difficult. *pauses* Tell me more."
"""


class MistralLLM:
    """
    Mistral Large client for generating empathic responses.
    Adapts prompts based on robot state and user signals.
    """

    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://api.mistral.ai/v1"
        self.client = httpx.AsyncClient(timeout=30.0)
        self.model = "mistral-large-latest"
        
        # Conversation history
        self.messages: list[dict] = []
        self.max_history = 20  # Keep last N messages

    async def generate_response(
        self,
        user_message: str,
        current_state: RobotState,
        signals: dict,
        audio_events: list[str] = None,
        signal_timeline: list[dict] = None,
        listener_signals: dict = None,
    ) -> Optional[str]:
        """
        Generate a response based on user message and current context.
        
        Args:
            user_message: What the user said
            current_state: Current robot state
            signals: Aggregated signal values during speech
            audio_events: Recent audio events (laughter, sigh, etc.)
            signal_timeline: Chronological signal changes during speech
            listener_signals: Signals observed while robot was speaking (user listening)
        
        Returns:
            Generated response text, or None on error
        """
        try:
            # Build system prompt with state-specific guidance
            system_prompt = self._build_system_prompt(
                current_state, signals, audio_events, signal_timeline, listener_signals
            )
            
            # Add user message to history
            self.messages.append({"role": "user", "content": user_message})
            
            # Trim history if needed
            if len(self.messages) > self.max_history:
                self.messages = self.messages[-self.max_history:]
            
            # Build request
            request_messages = [
                {"role": "system", "content": system_prompt},
                *self.messages
            ]
            
            response = await self.client.post(
                f"{self.base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.model,
                    "messages": request_messages,
                    "max_tokens": 150,  # Keep responses brief
                    "temperature": 0.7,
                }
            )
            
            if response.status_code == 200:
                result = response.json()
                assistant_message = result["choices"][0]["message"]["content"]
                
                # Clean up any stage directions that slipped through
                assistant_message = self._clean_for_tts(assistant_message)
                
                # Add to history
                self.messages.append({"role": "assistant", "content": assistant_message})
                
                logger.debug(f"LLM response: {assistant_message[:100]}...")
                return assistant_message
            else:
                logger.error(f"LLM API error: {response.status_code} - {response.text[:200]}")
                return None
        
        except Exception as e:
            logger.error(f"LLM error: {e}")
            return None

    def _build_system_prompt(
        self,
        state: RobotState,
        signals: dict,
        audio_events: list[str] = None,
        signal_timeline: list[dict] = None,
        listener_signals: dict = None
    ) -> str:
        """Build system prompt with state-specific guidance."""
        state_config = get_state_config(state)
        
        # Start with base prompt
        prompt_parts = [BASE_SYSTEM_PROMPT]
        
        # Add current state context
        prompt_parts.append(f"\n## Current State: {state_config.name}")
        prompt_parts.append(f"Your current feeling: \"{state_config.description}\"")
        
        # Add state-specific guidance
        if state_config.llm_guidance:
            prompt_parts.append(f"\nGuidance for this state:\n{state_config.llm_guidance}")
        
        # Add listener signals (what you observed while you were speaking)
        if listener_signals:
            listener_sigs = listener_signals.get("signals", {})
            listener_audio = listener_signals.get("audio_events", [])
            
            if listener_sigs or listener_audio:
                prompt_parts.append("\n## While you were speaking, the user showed:")
                
                # Social signals
                for signal, level in listener_sigs.items():
                    if signal == "engagement" and level == "disengaged":
                        prompt_parts.append("- Became disengaged or distracted")
                    elif signal == "confusion":
                        prompt_parts.append(f"- {level.capitalize()} confusion (may not have understood)")
                    elif signal == "frustration":
                        prompt_parts.append(f"- {level.capitalize()} frustration")
                    elif signal == "interest":
                        prompt_parts.append(f"- {level.capitalize()} interest")
                    elif signal == "skepticism":
                        prompt_parts.append(f"- {level.capitalize()} skepticism")
                    else:
                        prompt_parts.append(f"- {level.capitalize()} {signal}")
                
                # Audio events while listening
                for rel_time, event in listener_audio:
                    prompt_parts.append(f"- {event.capitalize()} (at {rel_time:.1f}s into your response)")
        
        # Add signal context - what you observe now as they speak
        prompt_parts.append("\n## What you observe about the user now:")
        
        # If we have a timeline, show how signals evolved during speech
        if signal_timeline and len(signal_timeline) > 1:
            prompt_parts.append("(Signal changes during their speech:)")
            for entry in signal_timeline[-4:]:  # Last 4 changes max
                time_str = f"{entry['time']:.1f}s"
                changes = []
                for sig, level in entry['signals'].items():
                    if level in ("medium", "high") or (sig == "engagement" and level == "disengaged"):
                        changes.append(f"{sig}={level}")
                if changes:
                    prompt_parts.append(f"  - At {time_str}: {', '.join(changes)}")
        
        # Engagement level
        engagement = signals.get("engagement")
        if engagement == "engaged":
            prompt_parts.append("- Highly engaged and attentive")
        elif engagement == "disengaged":
            prompt_parts.append("- Seems distracted or disengaged")
        elif engagement == "neutral":
            prompt_parts.append("- Moderately engaged")
        
        # Emotional signals (low/medium/high)
        stress = signals.get("stress")
        if stress == "high":
            prompt_parts.append("- Appears very stressed or tense")
        elif stress == "medium":
            prompt_parts.append("- Appears somewhat stressed")
        
        confusion = signals.get("confusion")
        if confusion == "high":
            prompt_parts.append("- Seems quite confused or uncertain")
        elif confusion == "medium":
            prompt_parts.append("- Seems a bit confused")
        
        if signals.get("hesitation") in ("medium", "high"):
            prompt_parts.append("- Showing hesitation or reluctance")
        
        frustration = signals.get("frustration")
        if frustration == "high":
            prompt_parts.append("- Showing significant frustration")
        elif frustration == "medium":
            prompt_parts.append("- Showing some frustration")
        
        if signals.get("interest") == "high":
            prompt_parts.append("- Showing genuine interest and curiosity")
        
        confidence = signals.get("confidence")
        if confidence == "low":
            prompt_parts.append("- Seems uncertain or lacking confidence")
        elif confidence == "high":
            prompt_parts.append("- Appears confident")
        
        if signals.get("skepticism") in ("medium", "high"):
            prompt_parts.append("- Showing some skepticism")
        
        agreement = signals.get("agreement")
        if agreement == "high":
            prompt_parts.append("- Nodding or showing agreement")
        elif signals.get("disagreement") in ("medium", "high"):
            prompt_parts.append("- May be disagreeing or unconvinced")
        
        # Add audio events during speech (now with timestamps)
        if audio_events:
            prompt_parts.append("\n## Sounds during their speech:")
            for timestamp, event in audio_events[-3:]:  # Last 3 events
                prompt_parts.append(f"- {event.capitalize()} at {timestamp:.1f}s")
        
        return "\n".join(prompt_parts)

    def clear_history(self):
        """Clear conversation history."""
        self.messages = []
        logger.info("Conversation history cleared")

    def _clean_for_tts(self, text: str) -> str:
        """Remove stage directions but preserve audio tags for ElevenLabs v3."""
        import re
        
        # Remove *action* style stage directions (asterisks)
        text = re.sub(r'\*[^*]+\*', '', text)
        
        # Remove (action) style stage directions (parentheses)
        text = re.sub(r'\([^)]+\)', '', text)
        
        # NOTE: We preserve [audio tags] for ElevenLabs v3
        # The TTS will interpret tags like [laughs], [sighs], [whispers], etc.
        
        # Clean up extra whitespace
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'\s+([.,!?])', r'\1', text)
        
        return text.strip()

    async def close(self):
        """Close the HTTP client."""
        await self.client.aclose()
