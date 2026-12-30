Post-hoc diagnostic (not part of the frozen audit). Audit augmented robot-training videos. A generative model
re-rendered a recorded robot video with a requested visual change; the recorded actions are reused as the label.

One sheet per item. Two blocks of 4 columns: row "S t=k" = SOURCE at frame k, row "G t=k" below = GENERATED at the
same frame (8 time points). Optional bottom strip: robot crops, S above G; a red ring marks the SOURCE end-effector at
the same pixel on both. You also get the task and the requested edit.

Remit: GROSS failures only. Few-cm offsets or few-frame lags = "same". Resolution, noise, colour grading and anything
the edit asks for are not failures. Answer only the questions below; the robot arm itself is out of scope here.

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
visible        yes/no. no = the robot action cannot be seen (too dark, washed out, occluded).

Output one JSON line per item, nothing else; note <= 12 words, naming the frames behind any failure:
{"item":"<id>","obj_behaviour":"","obj_appearance":"","scene_other":"","visible":"","note":""}
