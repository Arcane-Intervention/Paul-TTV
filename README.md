# Paul-TTV

Discord call notes for you and Paul. The bot sits in your voice call, records each speaker
separately, transcribes the audio with Mistral Voxtral, writes plain-English notes, and puts every
"we're dead" / "ok i died" moment in a red flagged section with a timestamp and the exact quote.

## How it works

1. `/notes start` makes the bot join your voice channel and record.
2. Audio is captured per speaker (Discord voice receive), downmixed to 16 kHz mono, and cut into
   utterances on silence. Nothing is mixed together, so speaker labels are exact, not guessed.
3. `/notes stop` sends each speaker's utterances to `POST /v1/audio/transcriptions`
   (`voxtral-mini-transcribe-3`, segment timestamps) in batches of up to 90 seconds.
4. Segments are merged into one chronological transcript, then summarised by a chat model.
5. Flags come from two independent passes:
   - a deterministic phrase pass (`we're dead`, `ok i died`, `i'm dead`, `we're cooked`, `wiped`,
     `gg`, `out of heals`, `he's dead`, bare `dead`, …) that always fires, and
   - a model pass that catches paraphrases.
   Both are merged and deduplicated, so a flag cannot be lost if the summary model has a bad day.
6. The channel gets an embed plus `notes.md` and `transcript.md` attachments.

If summarisation fails, you still get the transcript and every deterministically detected flag.

## Requirements

- Python 3.12 (voice receive imports `audioop`, which is gone in 3.13)
- `libopus` (`apt install libopus0`, or `brew install opus`)
- A Discord bot token
- A Mistral API key

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then fill in the values
```

`requirements.txt` installs `discord-ext-voice-recv` from a pinned fork commit. The PyPI release has
no DAVE (Discord's end-to-end voice encryption) support, and Discord disconnects voice clients that
cannot do DAVE. If you already installed the PyPI package, remove it first
(`pip uninstall discord-ext-voice-recv`), otherwise the two copies fight over the same module path.

## Discord setup

1. Create an application at <https://discord.com/developers/applications> and add a bot.
2. In **Bot → Privileged Gateway Intents**, enable **Server Members** (needed to know who is in the
   voice channel). Message Content is *not* needed.
3. Invite it with scopes `bot` and `applications.commands`, and permissions:
   View Channels, Send Messages, Embed Links, Attach Files, Read Message History, Connect, Speak.
4. Put the token in `.env` as `DISCORD_TOKEN`.

## Run

```bash
python -m paul_ttv_notes doctor    # checks imports, opus, and your Mistral key/models
python -m paul_ttv_notes run       # starts the bot
```

In Discord: join a voice channel, run `/notes start`, talk, then `/notes stop`. `/notes status` shows
whether a recording is running.

Notes are written to `sessions/<timestamp>-<channel>/`:

```
manifest.json     utterance list with per-speaker timings
audio/*.wav       one file per utterance (safe to delete)
notes.md          the notes that were posted
transcript.md     the full timestamped transcript
```

You can regenerate notes from a saved session without recording again:

```bash
python -m paul_ttv_notes notes sessions/2026-12-07T20-00-00-1234567890
```

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `DISCORD_TOKEN` | – | Bot token |
| `MISTRAL_API_KEY` | – | Mistral API key |
| `NOTES_CHANNEL_ID` | channel of `/notes start` | Where notes are posted |
| `GUILD_ID` | – | Sync slash commands to one guild immediately |
| `MISTRAL_TRANSCRIBE_MODEL` | `voxtral-mini-transcribe-3` | Speech-to-text model |
| `MISTRAL_CHAT_MODEL` | `mistral-small-latest` | Model that writes the notes (`mistral-large-latest` gives better notes) |
| `TRANSCRIPT_LANGUAGE` | `en` | Two-letter language code, empty to auto-detect |
| `CONTEXT_BIAS` | `Discord,GG,we're dead,I died,…` | Terms the transcriber should spell correctly |
| `EXTRA_FLAGS` | – | Extra literal phrases that always get flagged |
| `MAX_SESSION_MINUTES` | `120` | Hard stop, posts notes automatically |
| `DATA_DIR` | `sessions` | Where recordings and notes are written |

The bot also stops on its own two minutes after everyone leaves the channel.

## Known limits

- Voice receive is an undocumented Discord feature and this stack leans on an unmerged fork
  (DAVE decryption). If Discord changes the voice protocol, check the upstream PRs at
  [imayhaveborkedit/discord-ext-voice-recv](https://github.com/imayhaveborkedit/discord-ext-voice-recv).
- The bot must not be server-deafened; Discord sends no audio to a deafened bot. `/notes start`
  connects with `self_deaf=False, self_mute=True`.
- A speaker who talks while someone else talks is still transcribed correctly, but the notes model
  sees both lines next to each other with their timestamps.
- Transcription costs one request per ~90 seconds of speech per speaker, so long calls use a lot of
  audio tokens.
- Flags are literal on purpose. `dead` in any sentence is flagged, so expect some noise in exchange
  for never missing "ok i died".

## Tests

```bash
python -m pytest -q
```

60 unit tests cover the audio downmix, utterance splitting, batching, transcript merging, every flag
pattern, the flag/JSON merge, retries and error handling in the Mistral client, the full pipeline over
real multipart HTTP with a mock transport, and the embed builder.
