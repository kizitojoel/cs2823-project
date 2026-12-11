# Paper explainer (2026-12-10 version)

Plain-language notes for presenting the paper. Numbers are PushCube, 25 robot demos, 16 seeds, unless noted.
The older `poster_explainer.md` still explains the setup (policy, heads, labels, what 51% means).

## The story in five sentences
1. Extra 3D trajectories from action-free demonstrations help a policy a lot (51% to 78%), and random errors in
   them hardly matter.
2. Trajectories reconstructed from RGB video are accurate to 2 cm on the object and still almost useless (58%).
3. The reason is that the object moves only about half as far in the labels as it really did.
4. That happens because the depth model puts the gripper about 16 cm too close to the camera, and the usual way
   of converting the reconstruction to real-world units "fixes" this by shrinking the whole scene.
5. If the gripper and the object are converted to real-world units separately, the labels work again (69% to 78%).

## The mechanism, step by step
**What a reconstruction gives you.** From RGB alone, the tracker outputs 3D points whose overall size is unknown.
You have to convert them to metres in the robot's coordinate frame.

**The standard conversion: one similarity transform.** A similarity transform is one scale factor, one rotation
and one shift, applied to everything. We fit it in the first frame, where we assume we know where the cube and
the gripper really are. It finds the scale, rotation and shift that put the reconstructed points as close as
possible to those known positions.

**The hidden error: the depth gap.** In the first frame the gripper is really about 17 cm closer to the camera
than the cube. In the reconstruction it is about 31 cm closer. So the reconstruction is not just the real scene
at a different size; its internal layout is wrong. (Depth gap = difference in distance from the camera between
gripper and cube.)

**What the fit does about it.** No single scale, rotation and shift can fix a wrong layout. The best compromise
is to shrink everything to 0.61 of its size and rotate it by 25 degrees. After that, the cube and the gripper
both sit almost exactly on their true first-frame positions. That is why the position error looks small.

**Why that ruins the labels.** The same shrink applies to every later frame. A push of 11 cm becomes a push of
about 6 cm. The trajectory head is then taught, in every video, that pushed objects move half as far.

**How we know this is the cause.**
- Lifting the same 2D tracks with true depth gives the right travel (1.00). So tracking is fine.
- Giving the reconstruction one depth scale and no fit gives travel 1.15. So the depth does follow the motion.
- Correcting only the gripper's depth relative to the cube (one number per video), then doing the same fit,
  gives travel 0.99.
- Videos with a bigger depth-gap error have a smaller scale and a shorter push (correlation -0.81).

## The repairs (same tracks, different conversion)
| Conversion | Object travel | Object error | Success |
|---|---|---|---|
| One similarity transform (standard) | 0.55 | 2.2 cm | 58% |
| One depth scale, no fit | 1.13 | 17.1 cm | 69% |
| Standard fit after correcting the depth gap | 0.99 | 1.6 cm | 71% |
| Each object converted separately | 0.95 | 1.5 cm | 69% |
| Same, with the true camera intrinsics | 1.02 | 1.3 cm | 76% |
| Object placed on the table plane from its 2D tracks | 0.98 | 0.1 cm | 78% |
| Table plane for the object, PnP for the gripper | 0.98 | 0.1 cm | 77% |
| (reference) true depth / true labels | 0.96 / 1.00 | 0.2 / 0 cm | 82% / 78% |

The second row is the striking one: the object is 17 cm off, but it moves the right distance, and that beats
labels that are right to 2 cm.

PnP = computing an object's position from where its known points appear in the image, with no depth estimate.
It works for the gripper (large in the image) and poorly for the 4 cm cube (about 25 pixels wide).

## Dose-response
We took true labels and scaled how far the object moves: at 0.3 of the true travel the benefit is gone (52%),
at 0.55 it is 65%, at 1.0 it is 78%, and at 1.5 it is still fine (84%). Too little motion hurts; too much does
not. With gripper and object both at 0.55, success is 58%, the same as the real RGB-only labels.

## Is it just one depth model?
With scale fixed on the table, all three models we tried put the cube within 4 cm of the truth. None puts the
gripper right when it is raised: the tracker's front end puts it 19 cm too near; Depth Anything V2 and Depth Pro
put it 11 to 15 cm too far. Different direction, same size, same object.

## The second task (be upfront about this)
On PickCube the same error is in the reconstruction (gripper 13 cm too near, scene shrunk to 0.66), and the
standard conversion makes the labels harmful (38% against 47% with no labels). Converting objects separately
removes the harm (46%) but gives no gain; even true-depth reconstruction gets 60% of the 67% possible.
Grasping needs the gripper's position relative to the object to within a few centimetres, and our repairs leave
2 to 4 cm of error. So: the diagnosis carries over, the cure is only partial.

## Questions to expect
**Is this an artefact of your own alignment choice?** The choice is the standard one (a global similarity or a
global scale is how monocular reconstructions are usually put in metric units, and how 3D tracking benchmarks
score them by default). The underlying error, a wrong depth gap between manipulator and object, is in the depth
maps themselves, for three models.

**Why not just always align per object?** You should. It needs the camera pose, which the standard fit does not,
and it still leaves the focal-length error and per-object depth noise. Geometry (table plane, PnP) removes those.

**Does position error matter or not?** For pushing, much less than motion. For grasping, it matters too.

**Would this happen in real video?** Unknown. Rendered frames may be unusual input for depth models.
`notes/real_photo_protocol.md` describes a 15-minute check with photos.

**What assumptions favour you?** The first-frame layout is known, points come from simulator masks, the camera
is static and (for the repairs) calibrated, and the demonstrations are the same robot and task with actions removed.

## Claims that need a qualifier
- "The gripper is misplaced" is measured for three depth models on rendered video of one robot; the reason is
  not established.
- The gap-corrected fit restores travel (0.99) but reaches 71%, not 78%; what remains is not isolated.
- All PickCube conclusions rest on one reconstruction run of 100 demonstrations.
