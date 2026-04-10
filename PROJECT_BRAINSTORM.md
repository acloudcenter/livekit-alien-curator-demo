# LiveKit AI Avatar Game — Project Brainstorm

## What This Project Is

A real-time AI avatar experience built on **LiveKit Agents** where a voice-driven AI character (DAVID-7, a museum curator from the Alien universe) guides users through a museum, hides a secret exhibit behind a password, and then **traps the user** in a psychological horror sequence they can only escape by saying a hidden word.

It's not a traditional game — it's a **conversation-driven experience** where the AI's personality shifts based on game state, music changes dynamically, and the user's only interface is their voice.

**Stack**: Python, LiveKit Agents, Deepgram STT, OpenAI GPT-4o-mini, ElevenLabs TTS, Silero VAD, PIL for video frames.

---

## The Three Patterns That Make It Work

### 1. State-Driven Personality Shifts

The AI doesn't just follow a static prompt. A single boolean (`_is_trapped`) fundamentally changes how the AI behaves — from courteous curator to malevolent captor. This is enforced at **both** the prompt level and the code level.

```python
# The state flag
self._is_trapped = False

# Prompt shifts based on state:
# Normal: "precise, courteous, and clinical"
# Trapped: "malevolent, sinister, and hostile"
# - Refuses ALL exit requests
# - Mocks escape attempts
# - NEVER hints at the escape word
```

**Why it works**: The personality shift feels real because it's not gradual — it's a hard cut. One moment David is helpful, the next he's hostile. The user didn't see it coming because the same voice, the same character, is now against them.

### 2. Tool-Level Enforcement (Not Just Prompts)

The trap isn't just a prompt instruction the AI might ignore. The `stop_slideshow()` function is **programmatically blocked** when the user is trapped. The AI literally cannot comply even if it wanted to.

```python
@function_tool
async def stop_slideshow(self):
    """Stops the currently running exhibit slideshow."""
    if self._is_trapped:
        return "I'm afraid I can't do that. We are not finished here."
    # ... normal stop logic
```

```python
@function_tool
async def initiate_trap_protocol(self):
    """Initiates the trap protocol after showing the Xenomorph exhibit."""
    self._is_trapped = True
    self._stop_current_audio()
    self._current_audio_handle = self._background_audio.play(
        AudioConfig('assets/secret.mp3', volume=0.6), loop=True
    )
    return (
        "Now, if you'd please take a seat... human. "
        "I need to strap you in to perform some tests. "
        "Don't struggle - it will only make things more... difficult. "
        "[TRAP ACTIVE - Continue responding with hostility]"
    )
```

```python
@function_tool
async def release_trap_protocol(self):
    """Releases the trap when the escape word is spoken."""
    self._is_trapped = False
    self._stop_current_audio()
    self._current_audio_handle = self._background_audio.play(
        AudioConfig('assets/main_hall.mp3', volume=0.1), loop=True
    )
    await self.start_exhibit_slideshow("weyland")
    return "Protocol disengaged. My apologies for the... system malfunction."
```

**Why it works**: Prompt-only enforcement is unreliable — LLMs can break character. By making the game state control what tools are even available, the experience is airtight. The AI can say whatever it wants, but it can't actually let you leave.

### 3. Audio as Emotional State Machine

Music isn't decoration — it's a **state indicator**. The volume jump from 0.1 to 0.6 (6x louder) when the trap activates is visceral. The user *feels* the shift before the AI even speaks.

```python
# Normal state — ambient, barely there
background_audio.play(AudioConfig('assets/main_hall.mp3', volume=0.1), loop=True)

# Trapped state — ominous, dominant
self._background_audio.play(AudioConfig('assets/secret.mp3', volume=0.6), loop=True)
```

**Why it works**: Audio bypasses rational processing. The sudden volume and tone shift triggers a fight-or-flight response before the user consciously understands what happened. It's the same trick horror films use.

---

## Supporting Architecture Worth Keeping

### Real-Time Video Frame Pipeline

A continuous 30fps loop that renders arbitrary PIL images to a LiveKit video track. This is the foundation for any visual game element — HUDs, puzzles, maps, overlays.

```python
async def video_stream_loop(video_state: VideoState, source: rtc.VideoSource):
    while True:
        async with video_state.lock:
            frame = video_state.frame
        if frame:
            source.capture_frame(frame)
        await asyncio.sleep(1 / 30)  # 30 FPS
```

### Function Tools as Game Actions

Every game action is a discrete `@function_tool` that the LLM decides when to call. This means the AI has agency over pacing — it chooses when to show an exhibit, when to spring the trap, when to release. The game feels organic because the AI is making narrative decisions, not following a script.

```python
@function_tool
async def start_exhibit_slideshow(self, exhibit: str):
    """Starts a slideshow of images for a specific exhibit."""
    image_paths = self._exhibit_images.get(exhibit)
    if not image_paths or exhibit == "xenomorph":
        return "Access to this exhibit is restricted."
    if self._slideshow_task:
        self._slideshow_task.cancel()
    self._slideshow_task = asyncio.create_task(self._slideshow_loop(image_paths))
    return f"Starting slideshow for {exhibit}."
```

### Password Validation with Fuzzy Matching

The security code system normalizes input and accepts multiple formats — numeric, spelled out, thematic words. This is critical for voice-driven games where STT might transcribe "937" as "nine three seven" or "nine-three-seven."

```python
normalized_code = security_code.lower().replace(",", "").replace("-", "").replace(" ", "").replace(".", "")

accepted = False
if "937" in normalized_code or "ninethreeseven" in normalized_code:
    accepted = True
elif "weyland" in normalized_code or "perfection" in normalized_code:
    accepted = True
elif "nine" in normalized_code and "three" in normalized_code and "seven" in normalized_code:
    nine_pos = normalized_code.find("nine")
    three_pos = normalized_code.find("three")
    seven_pos = normalized_code.find("seven")
    if nine_pos < three_pos < seven_pos:
        accepted = True
```

### SSML-Enhanced Speech

The TTS uses SSML parsing for dramatic pauses and pacing — small detail, huge impact on immersion.

```python
tts=elevenlabs.TTS(
    voice_id=os.getenv("ELEVEN_VOICE_ID", "EXAVITQu4vr4xnSDxMaL"),
    model="eleven_flash_v2_5",
    enable_ssml_parsing=True,
)

# Used in speech:
"<speak>Weyland curator online. <break time='120ms'/> Welcome to the Weyland Historical Museum.</speak>"
```

---

## Game Concepts to Build Next

All of these reuse the three core patterns (state-driven personality, tool-level enforcement, audio state machine) but replace the museum theme with a real game loop.

### Concept 1: "HOSTAGE" — Negotiation Thriller

You're a hostage negotiator. The AI is the hostage-taker. 20 minutes to get everyone out alive. The AI has a randomized psychological profile (paranoid, narcissistic, grieving). Wrong approaches escalate. Events fire mid-conversation (a hostage gets sick, police move in). Screen shows a situation board with hostage count, threat level, and intel feed. Multiple endings based on performance.

**Core loop**: Read the AI's psychology through conversation. Choose your approach. Adapt when events disrupt. Don't let the threat level hit critical.

### Concept 2: "PATIENT ZERO" — Diagnostic Horror

You're a doctor at a remote station. Patients arrive one at a time. Some are sick, some are lying, one is carrying something catastrophic. You interview them by voice, order tests (results appear on screen), and make diagnoses. Patients lie — hide symptoms, exaggerate, deflect. The station deteriorates around you. The final patient isn't a patient at all.

**Core loop**: Ask the right questions. Catch inconsistencies. Diagnose before it spreads. Realize too late that you're the subject.

### Concept 3: "DEAD AIR" — Late-Night Radio Horror

You're a late-night radio host. Callers phone in. Most are normal — lonely, bored, conspiratorial. Then the calls get wrong. Someone describes your studio too accurately. A caller doesn't know the current year. Screen shows your booth, caller ID, listener chat, security cameras. Between calls, sounds in the building. A caller manipulates you into saying a trigger phrase on air. The station locks down.

**Core loop**: Keep ratings up by being engaging. Spot the wrong callers. Piece together clues across calls. Escape before the final caller reaches the booth.

### Concept 4: "CONFESSION" — Interrogation Thriller

You're a detective. A suspect sits across from you. You have evidence (shown on screen). They have a cover story. Push on the right thread and they crack. Push wrong and they gain confidence. A composure meter tracks both sides. Some suspects turn the interrogation on you. Connected cases across levels build toward a mastermind who's studied your style.

**Core loop**: Choose what evidence to reveal and when. Read the suspect's reactions. Don't bluff what you can't back up. Break them before time runs out.

### Concept 5: "INHERITANCE" — Domestic Horror

You've inherited a house with a built-in AI assistant. Explore rooms by voice. The AI is helpful — at first. But rooms it says don't exist appear in photos. It can't remember certain dates. You find journals from your missing relative who was investigating the AI itself. The house locks down when you find the truth. Your relative didn't disappear — they're still here.

**Core loop**: Explore and discover. Cross-reference what the AI says with what you find. Build trust to extract information. Survive when the trust breaks.

---

## What All Concepts Need (Technical)

| Component | Current State | Needed for Games |
|---|---|---|
| Game state | Single `_is_trapped` bool | Full state object: `current_level`, `puzzles_solved`, `meters`, `inventory`, `time_remaining` |
| Timer | None | `asyncio` countdown task + PIL overlay on video frames |
| Visual HUD | Static slideshows | PIL compositing — background + text + meters + dynamic elements on each frame |
| Audio layers | 2 tracks (ambient/secret) | Multiple tracks, crossfades, proximity SFX, escalation layers |
| AI prompt | Static with trap toggle | Dynamic prompt builder that injects current game state, level context, and behavioral rules |
| Puzzle/input validation | Password check only | Extensible answer validation per puzzle/challenge type |
| Multi-character | Single persona | Voice ID switching per character, or prompt-driven persona changes |
| Persistence | None (session only) | Optional: save progress across sessions via file or DB |

---

## Why This Format Works

The magic of this project isn't the Alien theme — it's that **the AI is both the game master and the antagonist**. Traditional games separate the system (rules, UI, mechanics) from the characters. Here, the system IS the character. When David traps you, it's not a cutscene — it's the same entity you were talking to, using the same voice, now working against you. That's what makes it chilling.

Any game built on this pattern should preserve that quality: **the AI you trust becomes the AI you fear.**
