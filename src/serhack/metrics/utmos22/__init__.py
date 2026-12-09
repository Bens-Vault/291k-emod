"""UTMOS22 strong learner (Saeki et al., 2022), vendored from tarepan/SpeechMOS v1.2.0.

``model.py`` and ``fairseq_alt.py`` are unmodified copies apart from one import path (see LICENSE,
MIT, Copyright (c) 2023 tarepan). SpeechMOS converts the official sarulab-speech/UTMOS22 strong-learner
checkpoint (MIT, Saruwatari & Koyama lab, University of Tokyo) to a pure-PyTorch model. The weights
are ``utmos22_strong_step7459_v1.pt`` from the SpeechMOS v1.0.0 release, sha256
38aa51ab79e2a4e09a1449758a4b37e9cbb2e8235a49662a732d33a9ba1e9bff. They load with weights_only=True.

The model has no padding mask (GroupNorm conv front end, a BLSTM over all frames, a mean over all frames),
so score one clip at a time.
"""
