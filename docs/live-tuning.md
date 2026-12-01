# Live tuning: switches and shaders changed while the title runs

Changing one switch used to mean a restart, and changing the translator meant a new
build as well. Then you had to get back to the same scene to compare. With live tuning
the title keeps running: a switch takes effect within about 100 ms, and a shader
translated by a newer build replaces the old one from the next draw. You see the
effect on screen, and you get frame times for each setting.

Both features are off unless their variable is set. Without them, each place that
reads a switch costs one extra atomic load.

## Switches: `VICTORY_LIVE_FILE`

`VICTORY_LIVE_FILE=<file>` points at a text file that the layer reads again whenever it
changes:

```text
# comments and blank lines are left alone
VICTORY_SPANS_QUICK=1
VICTORY_FAST_CORES=1
-VICTORY_KEEP_SHOWN        (as if the variable were not set)
```

- A line in the file wins over the environment the run started with.
- Delete a line to get the start value back.
- The F1 menu writes its changes to the same table. A menu setting that some code reads
  live therefore takes effect at once and the menu shows it as on now. If the file and
  the menu both set the same switch, the file wins.

**Which switches are live.** These switches see a change:

- the `toggled!` and `asked_for!` switches (`crates/victory-gpu/src/switch.rs`);
- `switch::on`;
- the switches in `victory-gpu` read once into a `OnceLock`. That covers about 430 of
  them, now read through `live_once!` (`crates/victory-gpu/src/live.rs`).

When the live file is in use and a switch has no live reader yet, the play log says so
next to the change. That happens when the switch:

- is read only at start;
- is read by the translator (`victory-shader`), whose translations are cached by switch;
- is read in `victory-hle`;
- is read by code that hasn't run yet.

**Safe to change?** The switches that `VICTORY_AB` flips (`crates/victory-gpu/src/ab.rs`)
are proven safe to change mid-run. For any other switch, the change's log line says it
isn't proven. Some switches choose a layout at start that later code relies on, so a
live change can break the picture or crash the run. A crash only costs a restart, as
before.

**What a change did.** The play log gets one line per stretch, where a stretch is the time
between two changes:

```text
live: stretch 3 (12.4 s): 731 frames, mean 16.94 ms, median 16.61, p90 18.20, 4123 draws a frame
live: VICTORY_SPANS_QUICK = 1
```

The first 250 ms after a change are left out of the stretch's numbers. Once a second the
layer also overwrites `<file>.stats` with one line of JSON: the last second and the
stretch so far (frames, mean, median, p90, draws), plus the settings in force.

## Shaders: `VICTORY_SHADER_OVERRIDE`

`VICTORY_SHADER_OVERRIDE=<folder>` is checked every 100 ms. A file in it named after a
shader (its 16-digit hash and its stage, as the logs name it) replaces that shader's
translation in every host pipeline that uses it:

| File | What it holds |
|---|---|
| `<hash>.<stage>.host` | A whole translation, as `victory live-shader` writes it. |
| `<hash>.<stage>.dxil` | The DXIL alone. The bindings stay those of the run's own translation, so the DXIL must declare the same ones. |

- `<stage>` is `vertex`, `pixel`, `mesh` or `compute`.
- Delete the file to get the run's own translation back.
- The pipelines are rebuilt on the live thread. Draws keep the old pipeline until the new
  one is ready.
- A pipeline the title hasn't drawn with yet picks up the override on its first draw.
- Pipelines built with a pixel shader's sample-mask twin keep their own.
- Old pipelines are never freed, because lists recorded with them may still be on the
  GPU. Expect a few per change.

**The loop for a change to the translator:**

1. **Save the containers.** Run with `VICTORY_SHADER_SAVE=<folder>` so the shaders you
   care about are saved as `<hash>.<stage>.cdxil`. The run's log names a shader's hash on
   its first bind.
2. **Build the changed translator** into a target folder apart from the running
   `victory.exe` (that file is locked while it runs).
3. **Translate and swap in.** Run
   `victory live-shader --to <override folder> <hash>.<stage>.cdxil ...` from that build.
   Set `VICTORY_HOST_WAVE` and `VICTORY_VIEW_LIMIT` to the values in the run's log, as for
   `victory translate --warm`. The files are written beside the target and renamed, so the
   title never reads half a file.
4. **Look.** The next frames use the new translation. Delete the files to compare with the
   old one.

## Tools

`analysis\automation\live.py` in the research library drives both features:

- `set`, `unset`, `drop` and `clear` edit the live file;
- `show` and `watch` print the stats;
- `compare A B` runs each side in turn for a few seconds, over several rounds, and prints
  the mean and p90 of each;
- `shader` and `shader-off` handle overrides.

`launch.py` gives every automated run `<run>\live.txt` and `<run>\shaders\`.
