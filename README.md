<h1 align="center">Behind the Shield:<br>Revisiting Active Defense against Audio Deepfake</h1>

<p align="center">
  <img src="https://img.shields.io/badge/AAAI_2027-Accepted-167D65?style=flat-square" alt="Accepted at AAAI 2027">
  <img src="https://img.shields.io/badge/Audio_Deepfake-Active_Defense-365DAB?style=flat-square" alt="Audio Deepfake · Active Defense">
</p>

<p align="center">
  <a href="#key-takeaways">Key Takeaways</a> &nbsp;·&nbsp;
  <a href="#code">Code</a>
</p>

**How well do active defenses protect speech, and how much effort is required to bypass these defenses?**

This repository accompanies our first measurement study of active defenses against audio deepfakes, accepted at **AAAI 2027**. We present a comprehensive benchmark to evaluate existing active defense mechanisms against audio deepfake attacks. 

## Key Takeaways

| Aspect | What we found |
| :--- | :--- |
| **01 · Security** | Effectiveness varies across security dimensions and utterances. Users should choose a defense based on the specific risks they want to address. |
| **02 · Usability** | Noticeable shifts in vocal timbre and degraded audio quality can make protected speech difficult to use in everyday settings. |
| **03 · Human Perception** | Human perception shows a clear security–usability trade-off, with existing protection methods struggling to satisfy both simultaneously. |
| **04 · Audio Processing Attacks** | Even off-the-shelf audio processing pipelines can weaken active defenses. |
| **05 · Segment Selection attacks** | Perturbations are unevenly distributed within an utterance. Attackers can exploit usable segments to bypass protection. |
| **06 · Cross-model Attack** | Attackers can easily bypass active defenses using diverse synthesis models. |
| **07 · Acoustic cues** | Many low-dimensional acoustic cues remain stable despite local variations in some features. |

