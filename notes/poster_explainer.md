# Poster explainer

Notes for presenting the poster. Numbers are the ones printed on the poster (16 training seeds, 100 test episodes each).

## The 30-second version

Robot demos with actions are expensive. Video is cheap but has no actions. I test whether 3D trajectories recovered
from video can serve as extra training signal for a robot policy.

- With perfect trajectories, success on a pushing task goes from 51% to 78%.
- With trajectories reconstructed from video, it depends on depth. Given true depth, the tracker matches the perfect
  labels (82%). From RGB alone, most of the gain is lost (58%).
- The loss traces to one thing: the estimated position of the object while it is being pushed.

## What we train, and what we train it to do

**We train one thing: the policy.** It is a small neural network. The tracker (SpatialTrackerV2) is a pretrained
model that we only run; we never train it.

**The policy is trained to do two jobs at once.**

| Job | Question it answers | Learns from | Used at test time |
|---|---|---|---|
| Action head | "What should the robot do for the next 8 steps?" | 25 robot demos (state + action) | Yes |
| Trajectory head | "Where will the gripper and the cube be over the next 8 steps?" | Action-free demonstrations (state + 3D motion) | No |

Both jobs read the same shared trunk, which turns the 14 input numbers into an internal summary of the scene.

**One training step.**

1. Take a batch of moments from the robot demos. The network predicts the actions. Measure the squared error against
   the expert's actions.
2. Take a batch of moments from the action-free demonstrations. The network predicts the future motion. Measure the
   squared error against the 3D trajectory label.
3. Add the two errors and adjust the network to reduce the sum. The trunk is adjusted by both; each head only by its own.

This repeats 1000 times. One run takes under a minute.

**Why the second job exists.** We only care about the first job. But 25 demos are too few to learn it well. The second
job has far more data, and to do it the trunk has to learn how the cube responds to the gripper. The action head then
works from that better summary. The motion-prediction job is a teacher for the trunk, then it is thrown away.

**What changes between experiments.** The network, the 25 robot demos and the training recipe stay the same. Only the
labels for the second job change: none, true, reconstructed with depth, reconstructed from RGB, shuffled, noisy, 2D.
Every number on the poster is the same policy trained with a different version of those labels.

**Policy input (14 numbers).** Gripper-tip position (3), cube position relative to the gripper tip (3), cube
orientation (4), goal position relative to the cube (3), gripper opening (1). No images.

**Policy output.** Action head: next 8 actions, each a gripper move in x, y, z plus a gripper command. Trajectory head:
for the next 8 steps, gripper displacement, gripper opening and the displacement of 32 points on the cube.

## Terms

- **Robot demo**: a recording of the scripted expert doing the task, with the state and the action at every step.
- **Action-free demonstration**: the same kind of recording with the actions deleted. It plays the role of video.
- **Label**: the 3D trajectory of the cube and gripper for an action-free demonstration.
- **51% success**: the policy solves 51 of 100 unseen start positions, averaged over 16 training runs. The test starts
  come from the same distribution as the demos; they are just new samples.
- **Seed**: one training run. It sets the network's starting weights and which 25 demos are drawn.
- **Tracking error**: the tracker follows the wrong pixel, or loses the point when it is hidden.
- **Geometry error**: the tracker follows the right pixel but places it at the wrong 3D location, because depth or the
  camera is misjudged.

## Column 1

### Motivation
Video shows motion but not motor commands. So we extract the motion in 3D (gripper path, object path) and have the
policy predict it.

### Setup
- Task: a Franka arm pushes a 4 cm cube into a target, in simulation (ManiSkill3 PushCube).
- Data: 25 robot demos with actions, plus 100 to 300 demonstrations of the same task with actions deleted.
- Score: fraction of 100 unseen start positions solved, averaged over 16 training runs.
- Camera picture: each demonstration is filmed from three random cameras. We use the view where the gripper does not
  hide the cube.

### Method
- Shared trunk, two heads (see above). Loss is the sum of two squared errors.
- Video never teaches actions directly. It improves the trunk.
- Labels from video: SpatialTrackerV2 follows 64 points on the cube and 64 on the gripper. We fit each object's
  position and orientation in every frame.
- Two settings. **True depth**: the tracker is given depth and cameras, like a calibrated depth camera.
  **RGB only**: it must estimate both. With true depth, any remaining error is tracking error; RGB only adds geometry
  error on top.

## Column 2

### Result 1: 3D labels help, when they are accurate

| Training data (25 robot demos) | Success | What to say |
|---|---|---|
| Robot demos only | 51% | Baseline |
| + true 3D labels | 78% | What perfect labels are worth |
| + reconstructed, true depth | 82% | Same as true labels; the 4-point difference is within noise |
| + reconstructed, RGB only | 58% | About a quarter of the gain |
| + 2D track targets | 63% | Less than half the gain of 3D |
| + shuffled labels | 55% | Control: wrong labels do nothing |

The plot shows the gain holds with fewer demos: 18% to 34% at 5 demos, 33% to 54% at 10.

### Result 2: the size of the error does not predict the damage
- We damaged the true labels on purpose. Random noise up to 8 cm, 20% scale errors and 8 cm offsets cost nothing.
- The RGB-only labels are off by only 2.2 cm on the cube, and lose most of the benefit.

**How big is 8 cm here?**

| Quantity | Size |
|---|---|
| Cube width | 4 cm |
| Distance the cube is pushed in a typical demonstration | 11 cm |
| Target radius | 10 cm |
| Noise we added, per axis, in every frame | up to 8 cm (about 13 cm in total distance) |
| RGB-only label error on the cube | 2.2 cm |

So the harmless noise moves the labelled cube by two cube-widths per axis, differently in every frame, which is
more than the whole push. Frame to frame the labelled path looks like a random scatter. It still costs nothing,
probably because it is zero on average: over about 20,000 frames the pluses and minuses cancel and the network
learns the average, which is the true motion. (We did not test that explanation directly.) The benefit only starts
to go at 16 cm (63%).

The RGB-only error is about a quarter of that size and does the damage, because it is not zero on average: every
video shortens the push and lifts the cube, so the average the network learns is itself wrong.
- So how large the error is does not tell you how much it hurts. The kind of error does.

### Takeaways
- Accurate 3D trajectories from action-free data are a strong training signal.
- The policy forgives random and constant errors. It does not forgive errors in how the object moves.
- Tracking is good enough for this task. Depth from a single camera is the barrier.

## Column 3

### Result 3: what breaks RGB-only labels

**Swap test.** Take the RGB-only labels and put the true value back for one part at a time.

| Part fixed | Its error | Success |
|---|---|---|
| Nothing | | 58% |
| Cube rotation | 38 degrees | 62% |
| Gripper position | 10 cm | 66% |
| Cube position | 2.2 cm | 74% |

Fixing the part with the smallest error restores the benefit. Fixing the larger ones does not.

**What is wrong with the cube position**, compared frame by frame with the truth:
- The push is shortened. The cube appears to travel 0.55 of its real distance (0.96 with true depth).
- The cube appears to rise 3.5 cm off the table during an 11 cm push.
- The error is 1.4 cm while the cube is still, and 5.6 cm by the end of the push.

These errors go the same way in nearly every video, so they do not cancel out over the dataset the way random noise
does. The trajectory head is consistently taught that a pushed cube moves half as far and floats.

**Depth picture.** Estimated depth looks right, but its scale is off by a different factor in each video (1.49 ± 0.54).

### 4D reconstruction is moving fast
Newer models that could replace the tracker's depth estimate: VGGT, SAM 2 and SAM 3D, D4RT, metric depth models.
Our result says what they must deliver: the object's position during contact.

## Next steps, in order

1. **Confirm the diagnosis.** Apply the measured shrink and lift to true labels and check that success falls to about
   58%. Minutes of compute.
2. **Fix the object's depth without a sensor.** The cube sits on a table, so its 2D track plus the known table plane
   gives its 3D position. Alternatives: a known object size, or the robot arm as a calibration target.
3. **Harder tasks.** PickCube and StackCube, where the object leaves the table and the gripper state matters.
4. **Real video.** DROID robot episodes with actions withheld, then human video.
5. **Image-based policy**, and SAM 2 masks in place of simulator masks.

## Questions to expect

**Isn't this the same task with the actions deleted?**
Yes. Same robot, same scene. That isolates whether reconstruction is accurate enough. Video that does not match the
robot is future work.

**Why not compute actions from the gripper trajectory (differential IK)?**
For same-robot video that would work, and we have not run it as a baseline. It does not extend to human video, and
the object's motion gives no actions at all. Predicting trajectories as a side task still works when no robot is in
the video.

**So the conclusion is that you need depth?**
For this task, yes. The contribution is locating the failure precisely (object position during the push) and showing
that error size is a poor predictor of damage.

**Is 82% better than 78%?**
No. It is within the noise across seeds.

**Does the policy see video?**
No. It takes 14 state numbers, and it is always tested on the true state.

**Are the test episodes out of distribution?**
No. Same distribution of start positions as the demos, new samples. The 51% reflects having only 25 demos.

**How would this work on a real robot?**
Gripper position comes from the robot's own sensors, the goal from the task, and the object's pose from a perception
system. Training would use a few teleoperated demos plus a lot of video turned into 3D trajectories. Two gaps: real
policies usually take images, and we test on perfect state.

## Claims on the poster that are stronger than the evidence

Add a qualifier if asked about these.

- "Both come from misjudged depth": a well-supported inference, not measured directly.
- The shrink and lift have not yet been shown to cause the drop. That is next step 1.
- "To about 1 cm": an estimate, not a measured threshold.
- The 2D-track baseline keeps the true 3D state as input, so it is not a full 2D pipeline.
- The descriptions of SAM 3D, D4RT and metric depth models were written from general knowledge and not checked
  against their papers.
