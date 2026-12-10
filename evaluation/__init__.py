"""ForenSynth evaluation: compares a pipeline run with independently annotated ground truth.

Independent of the reconstruction pipeline: it imports nothing from agents/ or pipeline/, only reads the run's
database, and the ground truth is never given to the agents. Deterministic and local by default (zero API calls).
"""
