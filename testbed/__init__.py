"""Real-GPU testbed for cell-level scheduling.

A central scheduler process drives K long-lived slot-worker processes on
the local GPU. The scheduler is ``looseleaf_sim.engine.Simulator`` run in
real time: the same state machine and the same ``policies`` objects, but
spawning, restoring, executing and evicting are real commands to the
workers, and their completions drive the event loop. See README.md.
"""
