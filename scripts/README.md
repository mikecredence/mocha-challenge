# Corpus-building scripts

These scripts build the lifting corpora compared in the paper. They run inside
a checkout of [TaatiTeam/CARE-PD](https://github.com/TaatiTeam/CARE-PD) at
commit `9bc22b0258b15369cd8b62f2de20c70b3754349f` with
`corpus/carepd_modifications.patch` applied (`git apply`), and require the
CARE-PD assets plus the source datasets obtained from their original authors.

## corpus/ -- lifting-pool builders

| Script | Pool in the paper (Table 2) |
|---|---|
| `gen_weargait.py` | `liftwg` -- two-site WearGait, whole trials (final system) |
| `gen_weargaitsp.py` | `liftwgsp` -- self-paced walks only |
| `gen_weargaitmore.py` | `liftwgmore` -- adds further walks, same subjects |
| `gen_weargaitall.py` | `liftwgall` -- adds 35 more subjects |
| `gen_weargait178.py` | three-site pool (last row of Table 2) |
| `gen_spseg.py` | `liftspseg` -- self-paced recordings cut into clips |
| `gen_mixseg.py` | `liftmixseg` -- mixed-task recordings cut into clips |
| `gen_bedlam.py` | `liftbedlam` -- BEDLAM synthetic motion |

Each script registers its pool as an additional lifting-pretraining cohort and
converts it to the H3.6M joint format via the CARE-PD `smpl2h36m` pipeline.
Encoders are then lifting-trained with the CARE-PD pretext harness
(`pretext/motionagformer/`), which the patch modifies to accept the added
cohorts; the paper's encoders use the unmodified Human3.6M pool plus one
added corpus each.

## ik/ -- WearGait-PD inertial-to-SMPL conversion

`msense_ik.py` (library), `msense_ik_batch.py` and `imu13_ik_oneshot.py`
(drivers) fit per-frame IMU orientations from WearGait-PD recordings to the
SMPL kinematic tree by inverse kinematics, as described in Section 2.2 of the
paper. They expect the WearGait-PD dataset layout (available from its authors)
and produce the SMPL sequences the pool builders consume.
