# TODO

Ordered. `[ ]` = pending, `[x]` = done.

## Now

- [ ] Fix HUD video codec to .avi MJPG
- [ ] Record detector-policy lap video on main
- [ ] Implement TrackCNN.confidence()

## CNN integration (branch cnn-vision)

- [ ] Add cnn_track_state observation term
- [ ] Register F1RacerRl-F1-Racer-F1-Car-CNN task
- [ ] Fine-tune PPO with --resume on CNN task
- [ ] Lap test CNN policy on tracks 100 and 101
- [ ] Record CNN-policy lap video
- [ ] Build CNN vs detector comparison page

## Next

- [ ] Learned segmentation head (approach B)
- [ ] Push cnn-vision and main to origin
- [ ] Fix find_latest() checkpoint path (looks in top-level logs/, actual path is f1_racer_rl/logs/)

## Parked

- [ ] Resume PPO course v3 rewrite (see ppo_course/REVIEW.md)
- [ ] Approach F: teacher-student distillation
