Audit augmented robot-training videos. A generative model re-rendered a recorded robot video with a requested visual
change; the recorded actions are reused as the label, so the robot, camera and manipulated object must behave as in
the source, and the change must be applied.

One sheet per item. Two blocks of 4 columns: row "S t=k" = SOURCE at frame k, row "G t=k" below = GENERATED at the
same frame (8 time points). Optional bottom strip: robot crops, S above G; a red ring marks the SOURCE end-effector at
the same pixel on both, so a faithful G gripper sits inside it. You also get the task and the requested edit.

Remit: GROSS failures only. Few-cm offsets or few-frame lags = "same". Resolution, noise, colour grading and anything
the edit asks for are not failures.

robot  same/different/unsure. different = arm or gripper clearly elsewhere (more than a gripper size) or open vs
       closed over several pairs, a different path/target, motion not completed, or entering/leaving at clearly
       different times.
camera same/different/unsure. different = static scene shifted, zoomed, rotated or re-framed. New style, same framing = same.
object same/different/unsure/na (the object named in the task). different = missing, duplicated, misplaced, not
       moving when the source moves it (or vice versa), turned into another object (unless the edit asks), contact at
       a clearly different time. na = no manipulated object visible in the source.
ghost  no/yes/unsure. yes = extra/duplicated/smeared arm or gripper, a robot part where the source has none, or a part vanishing.
edit   yes/partial/no. partial = visible but clearly weaker or only in part of the scene.
usable yes/no/unsure. yes only if robot=same, camera=same, object=same|na, ghost=no, edit=yes or clear partial, and
       the action is visible (not too dark or washed out). unsure only if the sheet cannot decide.


Also answer these three, splitting the object question above by what is wrong with it (they do not change the
answers above):
obj_behaviour  same/different/unsure/na. The object named in the task, judged by WHERE it is and HOW it moves,
       ignoring what it looks like. different = missing in G, at a clearly different place, not moving when the
       source moves it (or vice versa), moving along a clearly different path, grasped / released at a clearly
       different time, or the robot handles a different item (e.g. a duplicate) instead of it. na = no manipulated
       object visible in the source.
obj_appearance same/changed/unsure/na. The same object, judged by WHAT it looks like, ignoring where it is and how it
       moves. changed = colour, material, texture, shape or identity clearly differs from S in a way the edit does not
       ask for (for an edit that asks to change the object: a change other than the requested one).
scene_other    no/yes/unsure. yes = an unrequested gross change elsewhere: other objects appearing, vanishing,
       duplicating or changing identity, or scene parts changing beyond what the edit asks (not the manipulated
       object, not the robot).

Output one JSON line per item, nothing else; note <= 12 words, naming the frames behind any failure:
{"item":"<id>","robot":"","camera":"","object":"","ghost":"","edit":"","usable":"","obj_behaviour":"","obj_appearance":"","scene_other":"","note":""}
