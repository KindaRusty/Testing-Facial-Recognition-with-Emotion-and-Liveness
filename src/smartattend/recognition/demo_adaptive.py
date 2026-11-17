"""Easy demo of the adaptive template (#16 B): no photos, no model, no camera.

Fake "faces" are random 512-d vectors. Run from the repo root:
    python -m smartattend.recognition.demo_adaptive
"""

import numpy as np

from smartattend.recognition.adaptive_eval import evaluate_adaptive, spoof_test

rng = np.random.default_rng(0)


def unit(v):
    return v / np.linalg.norm(v)


def noisy(v, noise=0.02):
    return unit(v + rng.normal(size=512) * noise)


face = unit(rng.normal(size=512))                # the person's normal look
hat = unit(face + 0.6 * unit(rng.normal(size=512)))  # the person wearing a hat

enroll = [noisy(face) for _ in range(3)]         # enrolment photos
updates = [noisy(hat) for _ in range(20)]        # 20 logins with the hat
probes = [noisy(hat) for _ in range(10)]         # fresh hat photos to measure
spoofs = [noisy(face) for _ in range(5)]         # printed photo / phone

for thr in (0.37, 0.17):
    r = evaluate_adaptive(enroll, updates, probes, thr)
    print(f"threshold {thr}: score {r['mean_before']:.3f} -> {r['mean_after']:.3f} "
          f"(+{r['gain']:.3f}), updates applied {r['updates_applied']}/{r['updates_offered']}")
print("spoof cannot change the template:", spoof_test(enroll, spoofs, 0.37))