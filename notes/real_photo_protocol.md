# Real-footage check: does monocular depth misplace the hand relative to the object?

Separate from the simulation study. Run only if we decide the result is worth checking on real images.

## What the simulation found (the thing to test)
With scale fixed on the table, the depth model puts the cube within about 4 cm of its true depth and the
gripper about 19 cm too near the camera (at 0.9 m), even when the gripper is down at the table. A single
alignment for the whole scene turns that into shortened motion. The quantity to measure on real images is
therefore static: **the depth of a manipulator (a hand holding a tool) relative to the table and to an object
on it**. Photos are enough; no video is needed.

## What to photograph (about 12 photos, 15 minutes)
Scene, the same for every photo:
- A sheet of A4 or US Letter paper lying flat on a table, fully visible. Say which size.
- A small box (3 to 8 cm tall) standing on one corner of the paper, its base inside the corner.
  Measure its height.
- Your hand holding a pen upright, with the pen's tip touching the diagonally opposite corner of the paper.
  Keep the forearm coming in from the side, like a robot arm reaching in. Hold still.

Take 8 photos like this from different viewpoints: 0.6 to 1.2 m away, looking down at 20 to 60 degrees, from
the front, left and right. Use the main (1x) camera, no zoom, landscape.

Then 4 more with the pen tip resting on top of an upturned cup or a stack of books placed on that same corner
(measure the height of the support), so the hand is clearly above the table.

Put the photos in `data/real_photos/` with a text file `notes.txt` giving: paper size, box height, support
height, and which photos use the support. Do not crop or edit them (the EXIF focal length is used).

## What is computed
1. Camera pose and focal length from the four corners of the paper (known rectangle), cross-checked with EXIF.
2. True depth of three known points: paper corners (table), the centre of the box's top face, the pen tip.
3. Estimated depth at the same pixels from Depth Anything V2 and Depth Pro, with scale fixed on the paper.
4. Reported per model: box error and hand error under the table's scale, in cm and as a fraction of the
   camera distance. For these two models the simulation predicts a small box error, a small hand error when
   the pen tip is on the table, and a hand placed 10 cm or more too far when it is raised on the support.

Either outcome is reported. If real images show no such error, the paper says the effect may be specific to
rendered video.

## Cost and code
About 1 minute of GPU. The code exists:
- `exp/real_photos.py`: focal length and camera pose from the paper's corners, true depth of the known points,
  comparison with a depth map. Its geometry is checked on simulated frames (`--selftest`): focal length exact,
  object depth to 0.1 cm.
- `exp/run_depth.py --images <folder>`: Depth Anything V2 and Depth Pro on a folder of photos (env `depthx`).
- Still by hand: `annotations.json` with the paper's four corners and the hand region in each photo.
