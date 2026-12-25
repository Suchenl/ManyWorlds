"""Answer-known reference videos for metric validation (evaluation_protocol.md §6.1).

Kinematic replay only: every frame is rendered from a recorded (or perturbed) joint and
object state, physics is never stepped, so each negative differs from its positive in
exactly one target factor.
"""
