# Run the two-player gorge

The two operators share one Rapier scene. Player A sets the safety interlock. Player B releases the hinged bridge and confirms contact with its landing shoe. Player A can then cross. An early crossing command is denied by the simulation. Each camera renders the same state with the other player visible.

## Play the source world

With Node.js 22 or later and npm installed, run the following from the repository root. Open the printed local address. The buttons act on the next source frame and **Switch player** changes cameras.

```sh
cd examples/gorge/world
npm ci
npm start
```

## Capture guide frames

In another terminal in the same directory, run the recorder with an installed Chromium executable. Each JPEG is published by atomic rename. A state JSONL accompanies the frames. The capture clock advances one source frame at a time. Set `--view B` to record the second camera from the same action schedule.

```sh
npm run capture -- --chromium "$CHROME_BIN" --out live-A \
  --view A --frames 329 --actions actions.json
```

The bundled `actions.json` is an example controller for the playable world. It issues a deliberately premature crossing, followed by a release, a confirmation after seating and a second crossing. The recorded guide supplied in the parent folder comes from the project's previously logged player-A trajectory and has its own action timing.

## Choose the next action from generated video

Keep the world server running. From the **repository root**, create an output parent and start the capture. It creates the input directory immediately and waits for the renderer to finish loading. These commands assume the model environment from the [installation guide](models.md).

```sh
mkdir -p outputs
node examples/gorge/world/capture.mjs --chromium "$CHROME_BIN" \
  --out outputs/live-A --view A --frames 217 --interactive --rendered outputs/neural-A
```

Start the renderer in a second terminal, also at the repository root. The renderer timeout covers the time spent observing each generated chunk and entering an action.

```sh
csvr-render --weights "$CSVR_BASE" --adapter "$CSVR_ADAPTER" \
  --anchor examples/gorge/anchor.png --prompt-file examples/gorge/prompt.txt \
  --guide outputs/live-A --frames 217 --timeout 600 --out outputs/neural-A \
  --tae-weights "$CSVR_TAE" --precision fp8
```

In a third terminal, serve the output parent and open `http://127.0.0.1:8001/neural-A/`. The player displays each published MP4 in order. After watching a chunk, enter the action in the **capture** terminal or press Enter to advance. The capture sends it before collecting the next source chunk. This observer-paced mode makes the visual decision boundary explicit. For automatic replay, replace `--interactive` with `--actions examples/gorge/world/actions.json`.

```sh
python -m http.server 8001 --bind 127.0.0.1 --directory outputs
```

The bundled neural anchor and prompt correspond to Player A. Rendering a different camera requires a matching appearance anchor and prompt. The browser source renders either player directly.
