"""Self-contained, pandas-free SMPL -> 512-d MotionAGFormer feature extractor.

Replicates the CARE-PD repo pipeline (verified projection-exact vs the precomputed
world2cam npz; self-consistent ComBat+RF LODO = 0.60): SMPL fwd -> h36m joints ->
floor/XZ/face-Z+ canonicalization -> view rotation (backright +40deg yaw / sideright
X-) + world_to_camera -> [x,y]+confidence -> 81-frame windows -> crop_scale([-1,1])
-> frozen motionagformer-s backbone -> reshape(17,512).mean = 512-d; avg windows;
avg backright+sideright.

CURVE_ALL policy: face-Z+ + a generic "align first->mid walking direction to camera"
correction applied to EVERY walk (site-agnostic; identical for train and unseen test;
LODO 0.594 vs 0.586 plain). No slope correction. Vendored deps only: numpy + torch +
smplx + the bundled model/ package. NO pandas, NO repo imports (constants/fns inlined).
"""
import os

import numpy as np
import torch
from smplx.lbs import vertices2joints
from smplx.body_models import SMPL

from model.motion_encoder import MotionEncoder
from model.motionagformer.MotionAGFormer import MotionAGFormer


def load_pretrained_backbone(params, backbone_name):
    """MotionAGFormer-only loader (inlined to avoid model.backbone_loader, which
    eagerly imports poseformerv2/momask/etc. -> einops/timm, absent in Docker)."""
    import torch.nn as nn
    m = MotionAGFormer(
        n_layers=params['n_layers'], dim_in=params['dim_in'], dim_feat=params['dim_feat'],
        dim_rep=params['dim_rep'], dim_out=params['dim_out'], mlp_ratio=params['mlp_ratio'],
        act_layer=nn.GELU, attn_drop=params['attn_drop'], drop=params['drop'],
        drop_path=params['drop_path'], use_layer_scale=params['use_layer_scale'],
        layer_scale_init_value=params['layer_scale_init_value'],
        use_adaptive_fusion=params['use_adaptive_fusion'], num_heads=params['num_heads'],
        qkv_bias=params['qkv_bias'], qkv_scale=params['qkv_scale'],
        hierarchical=params['hierarchical'], num_joints=params['num_joints'],
        use_temporal_similarity=params['use_temporal_similarity'],
        temporal_connection_len=params['temporal_connection_len'], use_tcn=params['use_tcn'],
        graph_only=params['graph_only'], neighbour_num=params['neighbour_num'],
        n_frames=params['source_seq_len'])
    ck = torch.load(params['model_checkpoint_path'],
                    map_location=lambda s, l: s, weights_only=False)['model']
    sd = ck['state_dict'] if 'state_dict' in ck else ck
    md = m.state_dict()
    matched = {}
    for k, v in sd.items():
        kk = k[7:] if (k.startswith('module.') and not next(iter(md)).startswith('module.')) else k
        if kk in md and md[kk].shape == v.shape:
            matched[kk] = v
    md.update(matched)
    m.load_state_dict(md, strict=True)
    print(f'[INFO] MAF backbone: {len(matched)} layers loaded')
    return m


ROOT = os.path.dirname(os.path.abspath(__file__))
SEQ_LEN = 81
FACE = [1, 4, 14, 11]                 # r_hip, l_hip, sdr_r, sdr_l (h36m)
_MAJOR_JOINTS = list(range(17))       # identity reorder (h36m, non-mirrored)
SMPL_PATH = os.path.join(ROOT, 'assets', 'smpl', 'SMPL_NEUTRAL.pkl')
J_REG = os.path.join(ROOT, 'assets', 'J_regressor_h36m_correct.npy')
WEIGHTS = os.path.join(ROOT, 'assets', 'motionagformer-s-h36m.pth.tr')

_DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ---- quaternion + camera helpers (copied verbatim from repo smpl2h36m, pandas-free) ----
def qrot(q, v):
    assert q.shape[-1] == 4 and v.shape[-1] == 3 and q.shape[:-1] == v.shape[:-1]
    original_shape = list(v.shape)
    q = q.contiguous().view(-1, 4); v = v.contiguous().view(-1, 3)
    qvec = q[:, 1:]
    uv = torch.cross(qvec, v, dim=1)
    uuv = torch.cross(qvec, uv, dim=1)
    return (v + 2 * (q[:, :1] * uv + uuv)).view(original_shape)


def qrot_np(q, v):
    return qrot(torch.from_numpy(q).contiguous().float(),
               torch.from_numpy(v).contiguous().float()).numpy()


def qnormalize(q):
    return q / torch.norm(q, dim=-1, keepdim=True)


def qbetween(v0, v1):
    v = torch.cross(v0, v1, dim=-1)
    w = torch.sqrt((v0 ** 2).sum(-1, keepdim=True) * (v1 ** 2).sum(-1, keepdim=True)) \
        + (v0 * v1).sum(-1, keepdim=True)
    return qnormalize(torch.cat([w, v], dim=-1))


def qbetween_np(v0, v1):
    return qbetween(torch.from_numpy(v0).float(), torch.from_numpy(v1).float()).numpy()


def world_to_camera(X_w, R, t):
    t = t.reshape(1, 1, 3)
    return np.dot(X_w, R.T) + t


def generate_smpl_in_world(smpl_model, sequence, down_sample_rate, down):
    pose_world = np.asarray(sequence['pose']).reshape(-1, 24, 3)
    frame_number = pose_world.shape[0]
    betas = np.asarray(sequence['beta'])
    world_trans = np.asarray(sequence['trans'])
    if betas.shape[0] != frame_number:
        betas = np.tile(betas, (frame_number, 1))
    global_orient = torch.tensor(pose_world[:, 0:1, :], dtype=torch.float32)
    body_pose = torch.tensor(pose_world[:, 1:24, :], dtype=torch.float32)
    betas = torch.tensor(betas, dtype=torch.float32)
    if down_sample_rate > 1:
        global_orient = global_orient[down::down_sample_rate, ...]
        body_pose = body_pose[down::down_sample_rate, ...]
        betas = betas[down::down_sample_rate, ...]
        world_trans = world_trans[down::down_sample_rate, ...]
        frame_number = body_pose.shape[0]
    global_orient = global_orient.reshape(frame_number, -1).to(_DEVICE)
    body_pose = body_pose.reshape(frame_number, -1).to(_DEVICE)
    betas = betas.reshape(frame_number, -1).to(_DEVICE)
    world_trans = torch.tensor(world_trans, dtype=torch.float32).to(_DEVICE)
    zp = torch.zeros((frame_number, 3), dtype=torch.float32).to(_DEVICE)
    zh = torch.zeros((frame_number, 15, 3), dtype=torch.float32).to(_DEVICE)
    ze = torch.zeros((frame_number, 10), dtype=torch.float32).to(_DEVICE)
    out = smpl_model(betas=betas, body_pose=body_pose, global_orient=global_orient,
                     jaw_pose=zp, leye_pose=zp, reye_pose=zp,
                     left_hand_pose=zh, right_hand_pose=zh, expression=ze)
    out.vertices = out.vertices + world_trans[:, None, :]
    return out


def canon_and_project(hw, view):
    """floor/XZ/face-Z+ canonicalization + view rotation + world_to_camera (plain policy)."""
    hw = hw.copy()
    hw[:, :, 1] -= hw.min(axis=0).min(axis=0)[1]
    root_pos_init = hw[0]
    hw = hw - root_pos_init[0] * np.array([1, 0, 1])
    r_hip, l_hip, sdr_r, sdr_l = FACE
    across = (root_pos_init[r_hip] - root_pos_init[l_hip]) + (root_pos_init[sdr_r] - root_pos_init[sdr_l])
    across = across / np.sqrt((across ** 2).sum(-1))[..., np.newaxis]
    forward_init = np.cross(np.array([[0, 1, 0]]), across, axis=-1)
    forward_init = forward_init / np.sqrt((forward_init ** 2).sum(-1))[..., np.newaxis]
    target = np.array([[0, 0, 1]]) if view == 'backright' else np.array([[-1, 0, 0]])
    rq = np.ones(hw.shape[:-1] + (4,)) * qbetween_np(forward_init, target)
    hw = qrot_np(rq, hw)
    # curve_all policy: align first->mid walking direction to target (generic, site-agnostic)
    first = hw[0, 0]; mid = hw[hw.shape[0] // 2, 0]
    wd = mid - first; wd[1] = 0
    nrm = np.linalg.norm(wd)
    if nrm > 1e-8:
        wd = wd / nrm
        cq = np.ones(hw.shape[:-1] + (4,)) * qbetween_np(wd[np.newaxis, :], target)
        hw = qrot_np(cq, hw)
    y_cam = 1
    if view == 'backright':
        R = np.array([[-1, 0, 0], [0, -1, 0], [0, 0, 1]]); d = 2
        t = np.array([[0, y_cam, d]])
        a = np.deg2rad(40)
        R_y = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        hw = np.einsum('ij,fkj->fki', R_y, hw)
    else:  # sideright
        R = np.array([[-1, 0, 0], [0, -1, 0], [0, 0, 1]]); d = 5
        t = np.array([[0, y_cam, d]])
    return world_to_camera(hw, R, t)


def crop_scale(motion):
    result = motion.copy()
    valid = motion[motion[..., 2] != 0][:, :2]
    if len(valid) < 4:
        return np.zeros(motion.shape)
    xmin, xmax = valid[:, 0].min(), valid[:, 0].max()
    ymin, ymax = valid[:, 1].min(), valid[:, 1].max()
    scale = max(xmax - xmin, ymax - ymin)
    if scale == 0:
        return np.zeros(motion.shape)
    xs = (xmin + xmax - scale) / 2; ys = (ymin + ymax - scale) / 2
    result[..., :2] = (motion[..., :2] - [xs, ys]) / scale
    result[..., :2] = (result[..., :2] - 0.5) * 2
    return np.clip(result, -1, 1)


def to_clips(cam):
    T = cam.shape[0]
    if T < SEQ_LEN:
        return [(np.pad(cam, ((0, SEQ_LEN - T), (0, 0), (0, 0))), T)]
    clips, s = [], 0
    while (T - s) >= SEQ_LEN:
        clips.append((cam[s:s + SEQ_LEN], SEQ_LEN)); s += SEQ_LEN
    return clips


class MAFFeaturizer:
    def __init__(self, n_layers=16, dim_feat=128, weights_path=WEIGHTS):
        self.reg = torch.tensor(np.load(J_REG), dtype=torch.float32).to(_DEVICE)
        self.smpl = SMPL(model_path=SMPL_PATH, num_betas=10).to(_DEVICE)
        params = dict(backbone='motionagformer', dim_rep=512, num_joints=17,
                      merge_joints=False, classifier_hidden_dims=[], classifier_dropout=0.0,
                      medication=0, metadata=[], model_checkpoint_path=weights_path,
                      source_seq_len=SEQ_LEN, n_layers=n_layers, dim_in=3, dim_feat=dim_feat, dim_out=3,
                      mlp_ratio=4, attn_drop=0.0, drop=0.0, drop_path=0.0, use_layer_scale=True,
                      layer_scale_init_value=1e-5, use_adaptive_fusion=True, num_heads=8,
                      qkv_bias=False, qkv_scale=None, hierarchical=False,
                      use_temporal_similarity=True, neighbour_num=2, temporal_connection_len=1,
                      use_tcn=False, graph_only=False, pretrained_dataset_name='h36m')
        backbone = load_pretrained_backbone(params, 'motionagformer')
        self.model = MotionEncoder(backbone=backbone, params=params, num_classes=4,
                                   train_mode='classifier_only').to(_DEVICE).eval()

    @torch.no_grad()
    def _one_view(self, smpl_data, view, fps):
        dsr = max(1, int(fps / 30))
        out = generate_smpl_in_world(self.smpl, smpl_data, dsr, 0)
        hw = vertices2joints(self.reg, out.vertices).detach().cpu().numpy()
        cam = canon_and_project(hw, view)
        if cam.shape[0] < 30:
            return None
        vecs = []
        for clip, real in to_clips(cam):
            c = crop_scale(clip.copy())
            c[..., 2] = 1.0
            zero = np.all(c[..., :2] == 0, axis=(1, 2)); c[zero, :, 2] = 0
            c = c[:, _MAJOR_JOINTS, :]
            x = torch.tensor(c[None], dtype=torch.float32, device=_DEVICE)
            mask = torch.ones((1, SEQ_LEN), dtype=torch.bool, device=_DEVICE)
            mask[0, real:] = False
            feat = self.model.backbone(x)
            pooled = self.model.head(feat, mask, forward_classifier=False)
            vecs.append(pooled.squeeze(0).cpu().numpy().reshape(17, 512).mean(0))
        return None if not vecs else np.mean(vecs, 0)

    def featurize(self, sample):
        """SMPL sample dict (pose,trans,beta,fps) -> 512-d float vector, or None."""
        pose = np.asarray(sample['pose'], dtype=np.float32)
        if pose.ndim == 3 and pose.shape[1:] == (24, 3):
            pose = pose.reshape(pose.shape[0], 72)
        beta = sample.get('beta')
        beta = np.asarray(beta, dtype=np.float32) if beta is not None else np.zeros((1, 10), np.float32)
        sd = {'pose': pose, 'trans': np.asarray(sample.get('trans'), dtype=np.float32), 'beta': beta}
        fps = float(sample.get('fps') or 30.0)
        vs = [self._one_view(sd, v, fps) for v in ('backright', 'sideright')]
        vs = [v for v in vs if v is not None]
        return None if not vs else np.mean(vs, 0).astype(np.float64)
