# Roadmap: from the class project to a full paper

Written 2026-12-10, after the mechanism study. Numbers are PushCube, 25 robot demos, 16 seeds.

## What is established
1. 3D trajectory labels from action-free demonstrations help a small policy (51% to 78%), and the gain survives
   random and constant label errors of several centimetres.
2. With true depth the tracker's labels are as good as the truth (82%). From RGB alone, under the standard
   alignment (one similarity transform fitted on the first frame), they are not (58%), although they are accurate
   to 2 cm on the object.
3. The loss is shortened object motion (travel 0.55). A dose-response curve on true labels reproduces it.
4. Cause: the reconstruction places the gripper about 16 cm too near the camera relative to the object. One
   similarity transform absorbs that by scaling the scene to 0.61 and rotating it 25 degrees. Correcting that one
   relative depth per video restores travel to 0.99.
5. Alignment-only repairs on the same tracks: gap corrected 71%, per object 69%, per object with true intrinsics
   76%, table plane 78%, table plane plus PnP for the gripper 77%.
6. Position error does not predict usefulness across 13 video-derived label sets (r = -0.18); travel error does
   (r = -0.86). A label set that is off by 17 cm but has the right travel scores 69%.
7. Three depth models agree on the object and disagree on a raised gripper by 13 to 16 cm, in different directions.

## What a full paper still needs, in order of value
1. **Real footage.** `notes/real_photo_protocol.md`: still photos with a paper sheet for ground truth; minutes of
   GPU. Then DROID: the robot's own kinematics give the true gripper path; community calibration files
   (`KarlP/droid` on Hugging Face) give intrinsics and improved extrinsics for about 36k episodes; raw stereo
   video gives depth. The measure to report is the gripper-to-scene depth error, which needs no object truth.
2. **A second and third task from video.** PickCube rendering and tracking run through the same scripts
   (`--env PickCube-v1`, `TASK=pick`). StackCube would add a second object.
3. **More reconstruction models, scored by the measures that matter.** `exp/run_depth.py` caches depth from any
   model; `exp/diagnose_depthmaps.py` scores the object and the gripper against the table. Candidates: video depth
   models, VGGT itself, other feed-forward 4D trackers. Report depth-gap error and travel, not position error.
4. **Remove the favourable assumptions one by one**: first-frame layout (replace by a known object size or by
   robot kinematics), simulator masks (SAM 2), calibrated camera (estimate from the table plane), static camera.
5. **An image-based policy**, to check that the conclusions are not specific to a 14-number state.
6. **A reconstruction metric.** The finding suggests a benchmark quantity: relative-motion fidelity between a
   manipulator and the object it acts on, under per-object alignment. TAPVid-3D's per-trajectory and local
   scalings are related; a comparison would place the result in that literature.

## Open questions from this study
- Why does the front end pull the gripper near at any height, while single-image models push it away only when it
  is raised? Appearance of the rendered robot, or its size in the image? Texture and lighting ablations in the
  renderer would tell.
- The gap-corrected alignment restores travel (0.99) but reaches 71%, not 78%. The remaining errors are the
  rotation of the similarity transform and the focal length; untested which.
- PickCube: 2 cm of noise beats clean labels, and 8 cm is worse than no labels. Not understood.
- 2D box targets are below robot-only training at 25 demos, and pseudo-actions do not improve with label quality.

## Compute so far
About 45 GPU-hours in total across the project. One new alignment costs minutes of CPU and 0.3 GPU-hours for 16
seeds. One new depth model on 100 videos costs about 0.3 GPU-hours. Tracking 300 videos costs about 2.5 GPU-hours.
