# Reflex: a computer-use agent that acts in under a second

A voice-driven computer-use agent for Windows. It watches the screen, listens to
you and clicks or types, with **perception, speech, inference and execution
running concurrently** instead of taking turns.

Built for the Scogo AI challenge *"Put OpenAI's SkyDive into operation theater"*. Reflex is an independent project and is not affiliated with OpenAI.

![The button moves while the model is thinking: the traditional loop clicks where it used to be, Reflex notices and replans](demo/moved-button.gif)

> **Demo video (64 s, sound on):** [`demo/reflex-demo.mp4`](demo/reflex-demo.mp4).
> Real speech through local Whisper, the real Gemini model and the real mouse,
> with nothing sped up. The traditional loop and Reflex run on the same screens: a click
> (2.09 s vs 0.99 s), a button that moves mid-thought (missed vs hit after a
> replan), a mid-sentence correction and a three-step command. Re-record it with
> `python demo/demo.py` then `python demo/mix.py`.

## Results at a glance

Same model, prompt, image size and mouse code for both agents. The only
difference is the pipeline. Latency runs **from the moment you stop speaking to
the click landing**. Rows are medians of real trials on a real screen.

**Real model** (`gemini-3.1-flash-lite` on the free tier, 6 trials each, the same
30 screens and instructions for both agents):

| Scenario | Traditional loop | Reflex | Reflex + hedging |
|---|---|---|---|
| "click the A button" | 2.59 s, 5/6 | **1.87 s**, 5/6 (−28%) | **1.38 s**, 6/6 (−47%) |
| "click A then F then C", first click | 2.81 s | **2.14 s** (−24%) | **1.51 s** (−46%) |
| "click A then F then C", all done | 2.80 s, 5/6 | **2.63 s**, 5/6 (−6%) | **1.59 s**, 5/6 (−43%) |
| "click D, no, H" (mid-sentence correction) | 2.26 s, 5/6 | **1.79 s**, 5/6 (−21%) | **1.48 s**, 5/6 (−35%) |
| "click K when it appears", reaction time | 4.50 s, 5/6 | **1.62 s**, 5/6 (−64%) | **1.25 s**, 5/6 (−72%) |
| Button jumps while the agent is thinking | **0/6 succeed** | **6/6 succeed** (3.51 s) | **5/6 succeed** (2.73 s) |

*Hedging* sends a call someone is waiting on through two API keys at once and
uses whichever answer starts first (see below). It is a property of the model
call, not the pipeline, and a traditional loop could hedge too, so the middle
column is the fair pipeline-only comparison.

Both agents miss on the *same* screens (the model points at empty space), so
the remaining failures are the model's grounding, not the pipeline. The traditional
loop never hit a button that moved (0/6). Reflex saw the move every time,
dropped its stale click and replanned. Real latency is dominated by the model:
the free endpoint answered in 1.0–2.5 s per call on the day of this run, which
is why the real numbers sit above the 1-second target that the simulated
model (0.7 s per reply) shows the pipeline can reach. Raw logs:
`results/log-gemini-v2.txt`, `results/log-gemini-v2-concurrent.txt` and
`results/log-gemini-v2-concurrent-hedge2.txt`.

**Simulated model** (a stand-in with Gemini-like timing: about 0.7 s per reply; free and repeatable):

| Scenario | Traditional loop | Reflex | Change |
|---|---|---|---|
| "click the K button" | 1.48 s | **1.02 s** (0.73 s eager) | −31% (−51%) |
| "click A then F then C", all done | 1.57 s | **1.11 s** | −29% |
| "click D, no, H" (mid-sentence correction) | 1.52 s, 8/8 right | **1.05 s, 8/8 right** | −31% |
| Button jumps while the agent is thinking | **2/8 succeed** | **8/8 succeed** | no misclicks |
| "click X when it appears", reaction time | 1.21 s | **0.91 s** | −25% |
| Watching for 20 s: model calls | 22.7 | **7.3** | 3× fewer |

Speech front end (local Whisper `base.en` on an RTX 3050, real-time playback of
7 spoken commands): a *paused* partial transcript arrives **0.22 s** after you stop
speaking, the *final* one after **0.56 s**, and the two matched in **7/7**. All 7
were transcribed exactly.

## How it works

```mermaid
flowchart LR
    subgraph Perception [observe: thread, 30 FPS]
        S[screen grab<br/>mss, ~15 ms] --> D{changed?<br/>160x90 thumbnail}
        D -- yes --> L[(LatestFrame<br/>one slot,<br/>overwritten)]
    end
    subgraph Speech [listen: thread]
        M[mic 16 kHz] --> V[energy VAD] --> W[Whisper on GPU<br/>partial every 0.35 s]
        W --> I[(IntentBus<br/>version, goal,<br/>paused, final)]
    end
    subgraph Inference [infer: asyncio]
        L --> G{worth a call?}
        I --> G
        G --> R[Gemini, streaming<br/>one long-lived client]
        R --> P[line splitter:<br/>command per newline]
    end
    subgraph Execution [execute: asyncio]
        P --> Q[(ordered queue)] --> C{still valid?}
        C -- yes --> X[pynput mouse/keys]
        C -- no --> RP[drop + replan]
    end
    I -. "new wording: cancel" .-> R
    I -. "stop: flush, no model call" .-> Q
    RP -.-> G
```

Each box runs on its own and talks to the next through a tiny shared state,
never a blocking call:

* **observe** grabs the screen at 30 FPS in a thread, but only *publishes* a frame
  when a 160x90 grey thumbnail differs. The thumbnail diff takes under a
  millisecond, and JPEG encoding happens only for the frame inference actually
  sends.
* **listen** runs Whisper locally on the GPU. It emits a *partial* transcript
  while you talk, a *paused* one after 150 ms of quiet and a *final* one after
  500 ms.
* **infer** waits for something it hasn't seen yet, sends the newest frame and
  the newest words, and parses the streamed reply line by line.
* **execute** runs each command the moment its line is complete, after checking
  it is still valid.

## The four hard problems

### 1. The screen streams at 30 FPS, the model manages ~2: back pressure

Frames are **never queued**. The capture thread overwrites a single slot
(`LatestFrame`), so a slow consumer always reads the newest frame and the rest
are dropped for free. Across the 40 simulated trials, the observer captured
3,906 frames (30 FPS), published the 559 that had changed (14%), and the model
was called 69 times. No buffer grows and no frame waits in line, so a frame is at most one
capture period (33 ms) old when inference reads it.

Only one model call is in flight at a time, and the next one starts from
whatever frame is newest *then*. That matches the model's natural rate rather
than the screen's.

### 2. The UI changes while the model is still generating the click

Every command carries the frame it was planned on. Before acting, the executor
checks twice:

1. **Against the newest frame:** has the area around the target changed in the
   thumbnail?
2. **Just in time:** it grabs only the 72x72 pixels under the target, which takes
   about 1 ms, and compares them with what the model saw. This closes the gap
   between the last frame and the click itself. Without it, 1 in 6 moved-button
   trials still misclicked; with it, 18 out of 18 succeeded.

If either check fails, the command and the **rest of its reply** are dropped,
since later steps assumed the earlier ones happened. The agent then replans on
the current screen. The traditional loop has no such check: it clicked empty
space in 6 of 8 trials **and reported success**.

### 3. You change your instruction mid-sentence

* Every change of wording bumps the intent's `version`. A model call planning for
  older words is **cancelled immediately**, and queued commands from an older
  version are dropped by the executor.
* Plans made from an unfinished sentence are **speculative**: they run only if
  the final transcript matches the words they were planned from. "click D…"
  gets planned, the sentence becomes "click D, no, H", and the plan for D is
  thrown away unexecuted. In 8/8 trials no wrong button was ever clicked.
* A correction spoken as a *new* sentence ("no, the blue one") is joined to the
  instruction it corrects, so the model sees both.
* **"Stop"** is handled locally: it cancels the call in flight and empties the
  queue with no model round trip.

### 4. Continuously aware without burning credits

The model is called only when something it hasn't seen has happened:

| Situation | Calls |
|---|---|
| No goal, screen changing (video, clock, typing) | **0**. Perception keeps running locally for free. |
| New instruction | 1, started speculatively at the first pause. |
| After the agent acts | 1, on the first frame that shows the result. |
| Model said `WAIT` | Small changes such as a clock or spinner are ignored. A change covering more than 0.4% of the screen triggers a call at once, and so does a back-off timer (0.5 s doubling to 4 s). |
| Big change while a `WAIT` check is in flight | The obsolete call is cancelled and replaced. |

Waiting 20 s for a button to appear (with a clock ticking at 10 Hz) costs **7.3
calls instead of 22.7**, and the reaction once it appears is still faster: 0.83 s
against 1.79 s.

Each call is also cheap to process. Images go at 1024 px JPEG with Gemini's
`media_resolution=LOW` (about 280 image tokens instead of about 1,120), with
thinking set to `minimal`. The fixed system prompt comes first so its prefix can
be reused.

## Where the latency goes

With speculation at the first pause, the critical path from the end of speech is:

| Step | Traditional | Reflex |
|---|---|---|
| Notice you stopped | 0.56 s (final transcript) | **0.22 s** (paused partial) |
| Get a screenshot | grab + encode, ~70 ms | **0**: already captured and diffed |
| Model, time to first command | full reply | first **line**, ~50 ms sooner per extra command |
| Act on the 2nd and 3rd commands | after the whole reply | as each line completes |
| Check the click target | none | ~1 ms |

Variants measured (simulated model, "click K"):

| Speculation | Latency | Calls per task |
|---|---|---|
| off: wait for the final transcript | 1.38 s | 1 |
| **pause: plan at the first silence (default)** | **1.02 s** | **1** |
| eager: replan on every new word | 0.73 s | 3 |
| typed instruction, no speech at all | 0.78 s (traditional: 0.92 s) | 1 |

*Eager* is the lowest latency but costs a call per word. *Pause* takes
two-thirds of the gain for no extra calls, which is why it is the default.

## Design decisions and things I tried

* **Pick the fastest model that grounds well enough, not the smartest.** On 8
  board screenshots at `media_resolution=LOW` (622 input tokens per call):

  | Model | Time to first command | Hits |
  |---|---|---|
  | `gemini-3.1-flash-lite` (thinking minimal) | **1.04 s** | 7/8 |
  | `gemini-3.8-flash` (thinking low) | 26.7 s | 7/8 |
  | `gemini-3.5-flash` (thinking low) | 272 s, or 503 "high demand" | 8/8 |

  On the free tier the larger models queue for tens of seconds, which no
  pipeline can hide. Flash-Lite is the only one that fits a sub-second budget.
  `media_resolution=MEDIUM` added 0.2–0.45 s for no accuracy gain on this board.
* **The model is the floor.** With a text-only prompt the same keys answer in
  0.5–1.3 s. Reflex removes everything *around* the model (waiting for the
  final transcript, capturing and encoding, waiting for the whole reply, acting
  serially), so what is left is close to one model round trip. Getting below
  one second end to end needs either a faster endpoint or eager speculation,
  which overlaps the round trip with the end of the sentence (0.73 s simulated).
* **Hedged requests trim the model's slow tail.** The free endpoint's latency
  for the *same* request swings from 0.7 s to 2 s. Sending a call on two API
  keys at once and keeping the first answer (`--hedge 2`, `bench/hedge.py`, 12
  rounds on one board screenshot):

  | | Median | p90 | Worst |
  |---|---|---|---|
  | one call | 0.98 s | 1.60 s | 2.02 s |
  | first of two | **0.87 s** | **1.05 s** | **1.08 s** |

  Only calls someone is waiting on are hedged: a new instruction or a replan.
  Watching calls after `WAIT` are not, so an idle wait costs no more. Rate-limited
  racers fall back to a single call.
* **Streaming is not what makes it slow.** The first chunk of a streamed reply
  arrives as soon as a plain call's whole reply (median 1.21 s against 1.20 s,
  `bench/stream_vs_complete.py`). A one-line reply comes in a single chunk
  anyway. Streaming pays off on multi-step replies, where each step runs as its
  line arrives.
* **"Old frame" is not "stale frame".** A frame is only published when the
  screen changes, so on a still screen the newest frame can be seconds old and
  still exact. The first real run measured age from when the frame was
  *published* and dropped correct plans as "too old" whenever the model took
  more than a second or two: Reflex won 2/6 on a moving button instead of 6/6.
  Age is now measured from when the observer last *confirmed* the screen was
  unchanged, and a stale plan triggers a replan instead of giving up.
* **A locked screen looks like an idle one.** Two real benchmark runs scored
  0/60 because Windows locked the screen: `BitBlt` fails and the agents see no
  change. The observer now recovers from capture errors, and the harness waits
  while the screen is locked, keeps the display awake and excludes trials
  spoiled mid-way.

* **Why not Gemini Live (one bidirectional session for audio and video)?** It
  samples video at **1 FPS** and handles function calls sequentially, according
  to Google's Live API docs. That reintroduces the lock-step this design removes,
  and a 1 FPS sampler can miss the moment a button moves. A request-per-decision
  design over one warm HTTP/2 client keeps full control of *which* frame is seen
  and *when* to spend a call.
* **Why not WebRTC?** Capture, the model client and execution all run on the
  same machine, so there is no network hop for media to cross. WebRTC earns its
  keep when the agent runs remotely. `LatestFrame` is the seam: a WebRTC video
  track can publish into it instead of `mss`, and nothing downstream changes.
* **Local Whisper instead of a cloud STT:** no network round trip for speech.
  A short prompt priming Whisper for commands ("Click A, then F, then C. Click D,
  no, H.") took exact transcriptions from 5/7 to 7/7 at no extra latency.
  `small.en` was no more accurate and about 0.1 s slower, so `base.en` stays.
* **Coordinates as 0–1000 `(y, x)`**, the convention Gemini is trained on for
  pointing, mapped to physical pixels with per-monitor DPI awareness on.
* **One command per line.** The simplest grammar that can be executed the instant
  a newline arrives; JSON would need the closing brace.

## Related work

The speculative ideas here, acting on a prediction and committing it only if it
matches the real input, follow recent work on speculative actions for agents:
[Eidolon](https://arxiv.org/abs/2612.21689v1) (speculative OS-agent actions,
up to 1.44x step speed-up on OSWorld), [AOSpec](https://arxiv.org/html/2608.00881)
(action and observation co-speculation) and
[Speculative Actions](https://arxiv.org/html/2510.04371v2). Reflex speculates on
the *instruction* rather than the action: a plan made from a paused partial
transcript is lossless, because it is discarded unless the final transcript
matches.

## Run it

Windows 10/11, Python 3.12, an NVIDIA GPU is optional (Whisper falls back to the CPU).

```powershell
py -3.12 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
Set-Content .env "GEMINI_API_KEY=your-key"   # free at aistudio.google.com

.venv\Scripts\python -m reflex --hud              # speak instructions
.venv\Scripts\python -m reflex --hud --hedge 2    # with 2+ keys in .env: hedge urgent calls
.venv\Scripts\python -m reflex --no-mic           # type them instead
.venv\Scripts\python -m reflex --sequential --hud # the traditional loop
```

Benchmarks (they drive the real mouse; hands off while they run):

```powershell
.venv\Scripts\python -m pytest tests                                 # no screen needed
.venv\Scripts\python bench\speech.py                                 # speech latency
.venv\Scripts\python bench\run.py --backend simulated --trials 8     # free
.venv\Scripts\python bench\run.py --backend gemini --trials 5         # real model
```

## Layout

| Path | What |
|---|---|
| `reflex/frames.py` | screen capture, change detection, the one-slot frame mailbox, just-in-time patch check |
| `reflex/listen.py` | microphone, VAD, streaming Whisper with partial, paused and final transcripts |
| `reflex/intent.py` | the user's current instruction: versions, goals, corrections, "stop" |
| `reflex/agent.py` | the concurrent inference loop: when to call, cancellation, `WAIT` back-off |
| `reflex/executor.py` | staleness checks and mouse/keyboard |
| `reflex/baseline.py` | the traditional sequential loop |
| `reflex/model.py` | Gemini backend and the simulated backend |
| `bench/` | test board, benchmark harness, speech benchmark, hedging benchmark, spoken test commands |
| `demo/` | the scripted, recorded demo (`demo.py`) and the audio mixer (`mix.py`) |

## Limitations

* The benchmark board is synthetic: lettered buttons, so success can be scored
  automatically. Real apps add grounding errors that are the model's, not the
  pipeline's.
* The staleness check compares pixels, so an element that changes *in place*
  (a hover highlight or animation) can cause an unnecessary replan. It costs one
  extra call, never a wrong click.
* Speculation at a pause can be undone when you pause mid-sentence. That costs
  a cancelled call, never a wrong action.
* Windows only, primary monitor only.
